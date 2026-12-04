import { User } from 'firebase/auth';
import {
  collection,
  deleteDoc,
  doc,
  getDoc,
  getDocs,
  onSnapshot,
  orderBy,
  query,
  runTransaction,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
  writeBatch,
} from 'firebase/firestore';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import { computeUpdatedPreferenceWeights } from '../lib/preferenceLearning';
import {
  ColorCorrectionRecord,
  DEFAULT_WASH_RULES,
  Garment,
  GarmentImageDoc,
  GarmentStatus,
  LaundryBatchRecord,
  MoodCheckin,
  NON_WASHABLE_CATEGORIES,
  Outfit,
  resolveCategoryWashThreshold,
  SkinAnalysisRecord,
  StatusHistoryRecord,
  UserProfile,
  WearHistoryRecord,
  WeatherData,
} from '../types/bestfit';

function makeId(prefix: string): string {
  const rand = Math.random().toString(36).slice(2, 8);
  return `${prefix}_${Date.now()}_${rand}`;
}

export async function ensureUserProfile(user: User): Promise<UserProfile> {
  const userRef = doc(db, 'users', user.uid);
  try {
    const snap = await getDoc(userRef);
    if (snap.exists()) {
      return snap.data() as UserProfile;
    }

    const newProfile: UserProfile = {
      uid: user.uid,
      email: user.email || 'user@bestfit.app',
      displayName: user.displayName || user.email?.split('@')[0] || 'BestFit Member',
      photoUrl: user.photoURL || '',
      preferredLocation: 'San Francisco',
      genderNeutralMode: true,
      preferredTopSize: 'M',
      preferredBottomSize: '32',
      preferredShoeSize: '42',
      stylePreferences: ['Minimalist', 'Smart Casual'],
      preferredColors: ['Midnight Navy', 'Cream', 'Sky Blue'],
      undertone: 'unset',
      contrastLevel: 'unset',
      undertoneConfidence: 0,
      undertoneOverridden: false,
      recommendedColorFamilies: [],
      washRules: { ...DEFAULT_WASH_RULES },
      learnedColorWeights: {},
      learnedFormalityWeights: {},
      learnedCategoryWeights: {},
      preferenceUpdatedAtMs: Date.now(),
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    };

    await setDoc(userRef, newProfile);
    return newProfile;
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, `users/${user.uid}`);
  }
}

export function subscribeUserProfile(
  uid: string,
  onData: (profile: UserProfile | null) => void
) {
  const userRef = doc(db, 'users', uid);
  return onSnapshot(
    userRef,
    (snap) => {
      onData(snap.exists() ? (snap.data() as UserProfile) : null);
    },
    (err) => handleFirestoreError(err, OperationType.GET, `users/${uid}`)
  );
}

export async function updateUserProfile(
  uid: string,
  updates: Partial<
    Pick<
      UserProfile,
      | 'displayName'
      | 'photoUrl'
      | 'preferredLocation'
      | 'genderNeutralMode'
      | 'preferredTopSize'
      | 'preferredBottomSize'
      | 'preferredShoeSize'
      | 'stylePreferences'
      | 'preferredColors'
      | 'washRules'
    >
  >
) {
  const path = `users/${uid}`;
  try {
    await updateDoc(doc(db, 'users', uid), {
      ...updates,
      updatedAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export function subscribeGarments(uid: string, onData: (garments: Garment[]) => void) {
  const path = `users/${uid}/garments`;
  const q = query(
    collection(db, 'users', uid, 'garments'),
    where('userId', '==', uid),
    orderBy('createdAt', 'desc')
  );
  return onSnapshot(
    q,
    (snap) => {
      onData(snap.docs.map((d) => d.data() as Garment));
    },
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export async function createGarment(
  uid: string,
  input: Omit<
    Garment,
    'id' | 'userId' | 'wearCount' | 'wearsSinceWash' | 'donationFlag' | 'createdAt' | 'updatedAt'
  >,
  images?: { originalDataUrl: string; processedDataUrl: string; bgRemovalApplied: boolean }
): Promise<string> {
  const garmentId = makeId('gar');
  const path = `users/${uid}/garments/${garmentId}`;

  try {
    const batch = writeBatch(db);
    const garmentRef = doc(db, 'users', uid, 'garments', garmentId);

    const payload: Record<string, unknown> = {
      id: garmentId,
      userId: uid,
      name: input.name.slice(0, 140),
      category: input.category,
      subcategory: input.subcategory.slice(0, 80),
      primaryColor: input.primaryColor.slice(0, 50),
      primaryColorHex: input.primaryColorHex.slice(0, 16),
      secondaryColors: input.secondaryColors.slice(0, 6),
      pattern: input.pattern.slice(0, 60),
      fabricType: input.fabricType.slice(0, 80),
      fabricWeight: input.fabricWeight,
      formality: input.formality,
      seasons: input.seasons.slice(0, 5),
      description: input.description.slice(0, 600),
      aiConfidence: input.aiConfidence,
      aiSource: input.aiSource.slice(0, 60),
      status: input.status,
      wearCount: 0,
      wearsSinceWash: 0,
      washAfterWears: Math.max(0, Math.min(100, input.washAfterWears)),
      donationFlag: false,
      imageRef: images ? `firestore:${garmentId}` : input.imageRef,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    };

    if (input.lastWornAt) {
      payload.lastWornAt = input.lastWornAt;
    }
    if (input.colorModelVersion !== undefined) {
      payload.colorModelVersion = String(input.colorModelVersion).slice(0, 80);
    }
    if (input.colorMethod !== undefined) {
      payload.colorMethod = input.colorMethod;
    }
    if (typeof input.colorConfidence === 'number' && Number.isFinite(input.colorConfidence)) {
      payload.colorConfidence = Math.max(0, Math.min(1, Number(input.colorConfidence.toFixed(3))));
    }
    if (typeof input.colorUserCorrected === 'boolean') {
      payload.colorUserCorrected = input.colorUserCorrected;
    }
    if (input.colorPredictedAt !== undefined) {
      payload.colorPredictedAt = String(input.colorPredictedAt).slice(0, 50);
    }
    if (Array.isArray(input.secondaryColorDetails)) {
      payload.secondaryColorDetails = input.secondaryColorDetails.slice(0, 4);
    }
    if (input.classProbabilities && typeof input.classProbabilities === 'object') {
      payload.classProbabilities = input.classProbabilities;
    }
    if (typeof input.colorReviewRequired === 'boolean') {
      payload.colorReviewRequired = input.colorReviewRequired;
    }

    batch.set(garmentRef, payload);

    if (images) {
      const imgRef = doc(db, 'users', uid, 'garment_images', garmentId);
      const imgDoc: GarmentImageDoc = {
        userId: uid,
        garmentId,
        originalDataUrl: images.originalDataUrl.slice(0, 419000),
        processedDataUrl: images.processedDataUrl.slice(0, 419000),
        bgRemovalApplied: images.bgRemovalApplied,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      };
      batch.set(imgRef, imgDoc);
    }

    await batch.commit();
    return garmentId;
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export async function updateGarmentDetails(
  uid: string,
  garmentId: string,
  updates: Partial<
    Pick<
      Garment,
      | 'name'
      | 'category'
      | 'subcategory'
      | 'primaryColor'
      | 'primaryColorHex'
      | 'secondaryColors'
      | 'pattern'
      | 'fabricType'
      | 'fabricWeight'
      | 'formality'
      | 'seasons'
      | 'description'
      | 'washAfterWears'
      | 'donationFlag'
      | 'imageRef'
      | 'colorUserCorrected'
      | 'colorMethod'
      | 'colorReviewRequired'
      | 'colorModelVersion'
      | 'colorConfidence'
      | 'secondaryColorDetails'
      | 'classProbabilities'
    >
  >,
  newImages?: { originalDataUrl: string; processedDataUrl: string; bgRemovalApplied: boolean }
) {
  const path = `users/${uid}/garments/${garmentId}`;
  try {
    const batch = writeBatch(db);
    const cleanUpdates = Object.fromEntries(
      Object.entries(updates).filter(([, value]) => value !== undefined)
    );
    const gRef = doc(db, 'users', uid, 'garments', garmentId);
    batch.update(gRef, {
      ...cleanUpdates,
      ...(newImages ? { imageRef: `firestore:${garmentId}` } : {}),
      updatedAt: serverTimestamp(),
    });

    if (newImages) {
      const imgRef = doc(db, 'users', uid, 'garment_images', garmentId);
      const existing = await getDoc(imgRef);
      if (existing.exists()) {
        batch.update(imgRef, {
          originalDataUrl: newImages.originalDataUrl.slice(0, 419000),
          processedDataUrl: newImages.processedDataUrl.slice(0, 419000),
          bgRemovalApplied: newImages.bgRemovalApplied,
          updatedAt: serverTimestamp(),
        });
      } else {
        batch.set(imgRef, {
          userId: uid,
          garmentId,
          originalDataUrl: newImages.originalDataUrl.slice(0, 419000),
          processedDataUrl: newImages.processedDataUrl.slice(0, 419000),
          bgRemovalApplied: newImages.bgRemovalApplied,
          createdAt: serverTimestamp(),
          updatedAt: serverTimestamp(),
        });
      }
    }

    await batch.commit();
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function deleteGarment(uid: string, garmentId: string) {
  const path = `users/${uid}/garments/${garmentId}`;
  try {
    const batch = writeBatch(db);
    batch.delete(doc(db, 'users', uid, 'garments', garmentId));
    batch.delete(doc(db, 'users', uid, 'garment_images', garmentId));
    await batch.commit();
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, path);
  }
}

export function subscribeGarmentImages(
  uid: string,
  onData: (imagesByGarmentId: Record<string, GarmentImageDoc>) => void
) {
  const path = `users/${uid}/garment_images`;
  const q = query(collection(db, 'users', uid, 'garment_images'), where('userId', '==', uid));
  return onSnapshot(
    q,
    (snap) => {
      const map: Record<string, GarmentImageDoc> = {};
      for (const d of snap.docs) {
        const item = d.data() as GarmentImageDoc;
        map[item.garmentId] = item;
      }
      onData(map);
    },
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export async function updateGarmentStatus(
  uid: string,
  garment: Garment,
  toStatus: GarmentStatus,
  note = 'Manual status change'
) {
  if (garment.status === toStatus) return;
  const path = `users/${uid}/garments/${garment.id}`;
  try {
    const batch = writeBatch(db);
    const gRef = doc(db, 'users', uid, 'garments', garment.id);
    const resetWash = toStatus === 'available' && (garment.status === 'in_wash' || garment.status === 'in_cleaning');

    batch.update(gRef, {
      status: toStatus,
      ...(resetWash ? { wearsSinceWash: 0 } : {}),
      updatedAt: serverTimestamp(),
    });

    const histId = makeId('hist');
    const histRef = doc(db, 'users', uid, 'status_history', histId);
    batch.set(histRef, {
      id: histId,
      userId: uid,
      garmentId: garment.id,
      garmentName: garment.name,
      fromStatus: garment.status,
      toStatus,
      note: note.slice(0, 240),
      batchId: '',
      createdAt: serverTimestamp(),
    });

    await batch.commit();
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function batchUpdateLaundry(
  uid: string,
  garments: Garment[],
  action: 'mark_washed' | 'move_to_wash' | 'move_to_cleaning' | 'return_available',
  note = ''
) {
  if (garments.length === 0) return;
  const batchId = makeId('lbatch');
  const toStatus: GarmentStatus =
    action === 'mark_washed' || action === 'return_available'
      ? 'available'
      : action === 'move_to_wash'
      ? 'in_wash'
      : 'in_cleaning';

  try {
    const batch = writeBatch(db);

    const batchDocRef = doc(db, 'users', uid, 'laundry_batches', batchId);
    batch.set(batchDocRef, {
      id: batchId,
      userId: uid,
      action,
      garmentIds: garments.map((g) => g.id).slice(0, 100),
      itemCount: garments.length,
      note: note || `Batch action: ${action}`,
      createdAt: serverTimestamp(),
    });

    for (const g of garments.slice(0, 100)) {
      const gRef = doc(db, 'users', uid, 'garments', g.id);
      const resetWash = toStatus === 'available';
      batch.update(gRef, {
        status: toStatus,
        ...(resetWash ? { wearsSinceWash: 0 } : {}),
        updatedAt: serverTimestamp(),
      });

      const histId = makeId('hist');
      batch.set(doc(db, 'users', uid, 'status_history', histId), {
        id: histId,
        userId: uid,
        garmentId: g.id,
        garmentName: g.name,
        fromStatus: g.status,
        toStatus,
        note: note || `Batch ${action.replaceAll('_', ' ')}`,
        batchId,
        createdAt: serverTimestamp(),
      });
    }

    await batch.commit();
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, `users/${uid}/laundry_batches/${batchId}`);
  }
}

export async function toggleDonationArchive(
  uid: string,
  garment: Garment,
  options: { donationFlag?: boolean; status?: GarmentStatus }
) {
  const path = `users/${uid}/garments/${garment.id}`;
  try {
    await updateDoc(doc(db, 'users', uid, 'garments', garment.id), {
      donationFlag: options.donationFlag ?? garment.donationFlag,
      status: options.status ?? garment.status,
      updatedAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export function subscribeStatusHistory(
  uid: string,
  onData: (items: StatusHistoryRecord[]) => void
) {
  const path = `users/${uid}/status_history`;
  const q = query(
    collection(db, 'users', uid, 'status_history'),
    where('userId', '==', uid),
    orderBy('createdAt', 'desc')
  );
  return onSnapshot(
    q,
    (snap) => onData(snap.docs.map((d) => d.data() as StatusHistoryRecord)),
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export function subscribeLaundryBatches(
  uid: string,
  onData: (items: LaundryBatchRecord[]) => void
) {
  const path = `users/${uid}/laundry_batches`;
  const q = query(
    collection(db, 'users', uid, 'laundry_batches'),
    where('userId', '==', uid),
    orderBy('createdAt', 'desc')
  );
  return onSnapshot(
    q,
    (snap) => onData(snap.docs.map((d) => d.data() as LaundryBatchRecord)),
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export function subscribeOutfits(uid: string, onData: (outfits: Outfit[]) => void) {
  const path = `users/${uid}/outfits`;
  const q = query(
    collection(db, 'users', uid, 'outfits'),
    where('userId', '==', uid),
    orderBy('createdAt', 'desc')
  );
  return onSnapshot(
    q,
    (snap) => onData(snap.docs.map((d) => d.data() as Outfit)),
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export async function saveGeneratedOutfits(
  uid: string,
  outfits: Array<Omit<Outfit, 'id' | 'userId' | 'createdAt' | 'updatedAt'>>
): Promise<Outfit[]> {
  try {
    const batch = writeBatch(db);
    const created: Outfit[] = [];

    for (const o of outfits) {
      const outfitId = makeId('out');
      const ref = doc(db, 'users', uid, 'outfits', outfitId);
      const full: Outfit = {
        ...o,
        id: outfitId,
        userId: uid,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      };
      batch.set(ref, full);
      created.push(full);
    }

    await batch.commit();
    return created;
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, `users/${uid}/outfits`);
  }
}

export async function updateOutfitStatus(
  uid: string,
  outfit: Outfit,
  status: 'recommended' | 'selected' | 'saved' | 'rejected',
  _profile?: UserProfile | null
) {
  const path = `users/${uid}/outfits/${outfit.id}`;
  try {
    const outfitRef = doc(db, 'users', uid, 'outfits', outfit.id);
    const userRef = doc(db, 'users', uid);

    await runTransaction(db, async (transaction) => {
      const outfitSnap = await transaction.get(outfitRef);
      const profileSnap = await transaction.get(userRef);
      if (!outfitSnap.exists()) return;

      const liveOutfit = outfitSnap.data() as Outfit;
      const liveProfile = profileSnap.exists() ? (profileSnap.data() as UserProfile) : null;

      if (liveProfile && (status === 'selected' || status === 'saved' || status === 'rejected')) {
        const delta = status === 'rejected' ? -0.5 : 0.6;
        const prefRes = computeUpdatedPreferenceWeights({
          profile: liveProfile,
          items: liveOutfit.itemsSnapshot,
          eventKey: `status:${status}`,
          delta,
          processedEvents: liveOutfit.processedFeedbackEvents ?? [],
        });

        transaction.update(outfitRef, {
          status,
          processedFeedbackEvents: prefRes.nextProcessedEvents,
          updatedAt: serverTimestamp(),
        });

        if (prefRes.applied) {
          transaction.update(userRef, {
            learnedColorWeights: prefRes.nextColorWeights,
            learnedFormalityWeights: prefRes.nextFormalityWeights,
            learnedCategoryWeights: prefRes.nextCategoryWeights,
            preferenceUpdatedAtMs: prefRes.nextPreferenceUpdatedAtMs,
            updatedAt: serverTimestamp(),
          });
        }
      } else {
        transaction.update(outfitRef, {
          status,
          updatedAt: serverTimestamp(),
        });
      }
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function rateAndFeedbackOutfit(
  uid: string,
  outfit: Outfit,
  rating: number,
  feedbackNote: string,
  _profile?: UserProfile | null
) {
  const path = `users/${uid}/outfits/${outfit.id}`;
  try {
    const outfitRef = doc(db, 'users', uid, 'outfits', outfit.id);
    const userRef = doc(db, 'users', uid);

    await runTransaction(db, async (transaction) => {
      const outfitSnap = await transaction.get(outfitRef);
      const profileSnap = await transaction.get(userRef);
      if (!outfitSnap.exists()) return;

      const liveOutfit = outfitSnap.data() as Outfit;
      const liveProfile = profileSnap.exists() ? (profileSnap.data() as UserProfile) : null;
      const nextStatus =
        rating <= 2 && liveOutfit.status === 'recommended' ? 'rejected' : liveOutfit.status;

      if (liveProfile && rating > 0) {
        const delta = rating >= 4 ? 0.8 : rating <= 2 ? -0.7 : 0.1;
        const prefRes = computeUpdatedPreferenceWeights({
          profile: liveProfile,
          items: liveOutfit.itemsSnapshot,
          eventKey: `rating:${rating}`,
          delta,
          processedEvents: liveOutfit.processedFeedbackEvents ?? [],
        });

        transaction.update(outfitRef, {
          rating,
          feedbackNote: feedbackNote.slice(0, 400),
          status: nextStatus,
          processedFeedbackEvents: prefRes.nextProcessedEvents,
          updatedAt: serverTimestamp(),
        });

        if (prefRes.applied) {
          transaction.update(userRef, {
            learnedColorWeights: prefRes.nextColorWeights,
            learnedFormalityWeights: prefRes.nextFormalityWeights,
            learnedCategoryWeights: prefRes.nextCategoryWeights,
            preferenceUpdatedAtMs: prefRes.nextPreferenceUpdatedAtMs,
            updatedAt: serverTimestamp(),
          });
        }
      } else {
        transaction.update(outfitRef, {
          rating,
          feedbackNote: feedbackNote.slice(0, 400),
          status: nextStatus,
          updatedAt: serverTimestamp(),
        });
      }
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function resetLearnedPreferences(uid: string) {
  const path = `users/${uid}`;
  try {
    await updateDoc(doc(db, 'users', uid), {
      learnedColorWeights: {},
      learnedFormalityWeights: {},
      learnedCategoryWeights: {},
      preferenceUpdatedAtMs: Date.now(),
      updatedAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function persistSwappedOutfit(uid: string, updatedOutfit: Outfit) {
  const path = `users/${uid}/outfits/${updatedOutfit.id}`;
  try {
    await updateDoc(doc(db, 'users', uid, 'outfits', updatedOutfit.id), {
      garmentIds: updatedOutfit.garmentIds,
      itemsSnapshot: updatedOutfit.itemsSnapshot,
      score: updatedOutfit.score,
      scoreBreakdown: updatedOutfit.scoreBreakdown,
      colorHarmonyType: updatedOutfit.colorHarmonyType,
      colorHarmonyExplanation: updatedOutfit.colorHarmonyExplanation,
      weatherExplanation: updatedOutfit.weatherExplanation,
      stylingExplanation: updatedOutfit.stylingExplanation,
      updatedAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function confirmOutfitWornToday(
  uid: string,
  outfit: Outfit,
  _garments: Garment[],
  wornDate: string, // YYYY-MM-DD
  _profile?: UserProfile | null
): Promise<{ alreadyConfirmed: boolean; movedToWashNames: string[] }> {
  const wearId = `wear_${outfit.id}_${wornDate}`;
  const path = `users/${uid}/wear_history/${wearId}`;

  try {
    const wearRef = doc(db, 'users', uid, 'wear_history', wearId);
    const outfitRef = doc(db, 'users', uid, 'outfits', outfit.id);
    const userRef = doc(db, 'users', uid);

    return await runTransaction(db, async (transaction) => {
      // Phase 1: ALL transaction reads first
      const wearSnap = await transaction.get(wearRef);
      const outfitSnap = await transaction.get(outfitRef);
      const profileSnap = await transaction.get(userRef);

      if (wearSnap.exists()) {
        return { alreadyConfirmed: true, movedToWashNames: [] };
      }

      const liveOutfit = outfitSnap.exists() ? (outfitSnap.data() as Outfit) : outfit;
      if (liveOutfit.wornConfirmedDates.includes(wornDate)) {
        return { alreadyConfirmed: true, movedToWashNames: [] };
      }

      const liveProfile = profileSnap.exists() ? (profileSnap.data() as UserProfile) : null;
      const garmentSnaps = await Promise.all(
        liveOutfit.garmentIds.map((gId) => transaction.get(doc(db, 'users', uid, 'garments', gId)))
      );

      // Phase 2: ALL transaction writes
      const movedToWashNames: string[] = [];

      const wearRecord: WearHistoryRecord = {
        id: wearId,
        userId: uid,
        outfitId: liveOutfit.id,
        outfitTitle: liveOutfit.title,
        occasion: liveOutfit.occasion,
        wornDate,
        garmentIds: liveOutfit.garmentIds,
        garmentNames: liveOutfit.itemsSnapshot.map((i) => i.name),
        createdAt: serverTimestamp(),
      };
      transaction.set(wearRef, wearRecord);

      for (const gSnap of garmentSnaps) {
        if (!gSnap.exists()) continue;
        const g = gSnap.data() as Garment;
        const nextWearsSinceWash = g.wearsSinceWash + 1;
        const ruleThreshold =
          g.washAfterWears <= 0
            ? 0
            : resolveCategoryWashThreshold(g.category, liveProfile?.washRules) ??
              g.washAfterWears ??
              DEFAULT_WASH_RULES[g.category] ??
              1;
        const shouldMoveToWash =
          ruleThreshold > 0 &&
          !(NON_WASHABLE_CATEGORIES.has(g.category) && g.washAfterWears <= 0) &&
          nextWearsSinceWash >= ruleThreshold &&
          g.status === 'available';

        transaction.update(gSnap.ref, {
          wearCount: g.wearCount + 1,
          wearsSinceWash: nextWearsSinceWash,
          lastWornAt: wornDate,
          status: shouldMoveToWash ? 'in_wash' : g.status,
          updatedAt: serverTimestamp(),
        });

        if (shouldMoveToWash) {
          movedToWashNames.push(g.name);
          const histId = makeId('hist');
          transaction.set(doc(db, 'users', uid, 'status_history', histId), {
            id: histId,
            userId: uid,
            garmentId: g.id,
            garmentName: g.name,
            fromStatus: g.status,
            toStatus: 'in_wash',
            note: `Auto-moved after wear (${nextWearsSinceWash}/${ruleThreshold} wears) on ${wornDate}`,
            batchId: '',
            createdAt: serverTimestamp(),
          });
        }
      }

      const nextDates = [...liveOutfit.wornConfirmedDates, wornDate].slice(-60);
      if (liveProfile) {
        const prefRes = computeUpdatedPreferenceWeights({
          profile: liveProfile,
          items: liveOutfit.itemsSnapshot,
          eventKey: `worn:${wornDate}`,
          delta: 1.0,
          processedEvents: liveOutfit.processedFeedbackEvents ?? [],
        });

        transaction.update(outfitRef, {
          wornConfirmedDates: nextDates,
          status: 'selected',
          processedFeedbackEvents: prefRes.nextProcessedEvents,
          updatedAt: serverTimestamp(),
        });

        if (prefRes.applied) {
          transaction.update(userRef, {
            learnedColorWeights: prefRes.nextColorWeights,
            learnedFormalityWeights: prefRes.nextFormalityWeights,
            learnedCategoryWeights: prefRes.nextCategoryWeights,
            preferenceUpdatedAtMs: prefRes.nextPreferenceUpdatedAtMs,
            updatedAt: serverTimestamp(),
          });
        }
      } else {
        transaction.update(outfitRef, {
          wornConfirmedDates: nextDates,
          status: 'selected',
          updatedAt: serverTimestamp(),
        });
      }

      return { alreadyConfirmed: false, movedToWashNames };
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, path);
  }
}

export function subscribeWearHistory(
  uid: string,
  onData: (records: WearHistoryRecord[]) => void
) {
  const path = `users/${uid}/wear_history`;
  const q = query(
    collection(db, 'users', uid, 'wear_history'),
    where('userId', '==', uid),
    orderBy('createdAt', 'desc')
  );
  return onSnapshot(
    q,
    (snap) => onData(snap.docs.map((d) => d.data() as WearHistoryRecord)),
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export function subscribeMoodCheckins(
  uid: string,
  onData: (items: MoodCheckin[]) => void
) {
  const path = `users/${uid}/mood_checkins`;
  const q = query(
    collection(db, 'users', uid, 'mood_checkins'),
    where('userId', '==', uid),
    orderBy('createdAt', 'desc')
  );
  return onSnapshot(
    q,
    (snap) => onData(snap.docs.map((d) => d.data() as MoodCheckin)),
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export async function createMoodCheckin(
  uid: string,
  input: { mood: string; customMood: string; note: string; source: 'manual' | 'expression_assisted' }
) {
  const id = makeId('mood');
  const path = `users/${uid}/mood_checkins/${id}`;
  try {
    await setDoc(doc(db, 'users', uid, 'mood_checkins', id), {
      id,
      userId: uid,
      mood: input.mood.slice(0, 60),
      customMood: input.customMood.slice(0, 80),
      note: input.note.slice(0, 240),
      source: input.source,
      createdAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export function subscribeSkinAnalyses(
  uid: string,
  onData: (items: SkinAnalysisRecord[]) => void
) {
  const path = `users/${uid}/skin_analyses`;
  const q = query(
    collection(db, 'users', uid, 'skin_analyses'),
    where('userId', '==', uid),
    orderBy('createdAt', 'desc')
  );
  return onSnapshot(
    q,
    (snap) => onData(snap.docs.map((d) => d.data() as SkinAnalysisRecord)),
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export async function saveSkinAnalysis(
  uid: string,
  input: Omit<SkinAnalysisRecord, 'id' | 'userId' | 'createdAt'>
): Promise<string> {
  const id = makeId('skin');
  try {
    const batch = writeBatch(db);
    batch.set(doc(db, 'users', uid, 'skin_analyses', id), {
      id,
      userId: uid,
      ...input,
      createdAt: serverTimestamp(),
    });
    batch.update(doc(db, 'users', uid), {
      undertone: input.undertone,
      contrastLevel: input.contrastLevel,
      undertoneConfidence: input.confidence,
      undertoneOverridden: input.overridden,
      recommendedColorFamilies: input.recommendedColors.slice(0, 12),
      updatedAt: serverTimestamp(),
    });
    await batch.commit();
    return id;
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, `users/${uid}/skin_analyses/${id}`);
  }
}

export async function overrideProfileUndertone(
  uid: string,
  undertone: 'warm' | 'cool' | 'neutral' | 'unset',
  contrastLevel: 'high' | 'medium' | 'low' | 'unset',
  recommendedColorFamilies: string[]
) {
  const path = `users/${uid}`;
  try {
    await updateDoc(doc(db, 'users', uid), {
      undertone,
      contrastLevel,
      undertoneConfidence: undertone === 'unset' ? 0 : 1,
      undertoneOverridden: undertone !== 'unset',
      recommendedColorFamilies: recommendedColorFamilies.slice(0, 12),
      updatedAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function saveWeatherSnapshot(uid: string, weather: WeatherData) {
  const id = makeId('wx');
  const path = `users/${uid}/weather_snapshots/${id}`;
  try {
    await setDoc(doc(db, 'users', uid, 'weather_snapshots', id), {
      id,
      userId: uid,
      locationName: weather.locationName.slice(0, 120),
      temperatureC: weather.temperatureC,
      feelsLikeC: weather.feelsLikeC,
      humidity: weather.humidity,
      rainProbability: weather.rainProbability,
      condition: weather.condition.slice(0, 80),
      windKph: weather.windKph,
      source: weather.source.slice(0, 60),
      createdAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export async function recordColorCorrection(
  uid: string,
  input: Omit<ColorCorrectionRecord, 'id' | 'userId' | 'createdAt'>
): Promise<string> {
  const id = makeId('ccor');
  const path = `users/${uid}/color_corrections/${id}`;
  try {
    const payload: Record<string, unknown> = {
      id,
      userId: uid,
      garmentId: input.garmentId.slice(0, 128),
      predictedColor: input.predictedColor.slice(0, 50),
      predictedHex: input.predictedHex.slice(0, 16),
      correctedColor: input.correctedColor.slice(0, 50),
      correctedHex: input.correctedHex.slice(0, 16),
      modelVersion: input.modelVersion.slice(0, 80),
      confidence: Math.max(0, Math.min(1, Number(input.confidence.toFixed(3)))),
      consentForTraining: Boolean(input.consentForTraining),
      createdAt: serverTimestamp(),
    };
    if (input.consentForTraining && input.imageDataUrl) {
      payload.imageDataUrl = input.imageDataUrl.slice(0, 419000);
    }
    await setDoc(doc(db, 'users', uid, 'color_corrections', id), payload);
    return id;
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export function subscribeColorCorrections(
  uid: string,
  onData: (items: ColorCorrectionRecord[]) => void
) {
  const path = `users/${uid}/color_corrections`;
  const q = query(
    collection(db, 'users', uid, 'color_corrections'),
    where('userId', '==', uid),
    orderBy('createdAt', 'desc')
  );
  return onSnapshot(
    q,
    (snap) => onData(snap.docs.map((d) => d.data() as ColorCorrectionRecord)),
    (err) => handleFirestoreError(err, OperationType.LIST, path)
  );
}

export async function deleteAllUserData(uid: string) {
  const subcollections = [
    'garments',
    'garment_images',
    'status_history',
    'laundry_batches',
    'outfits',
    'wear_history',
    'mood_checkins',
    'skin_analyses',
    'weather_snapshots',
    'color_corrections',
  ];
  try {
    for (const sub of subcollections) {
      const snap = await getDocs(
        query(collection(db, 'users', uid, sub), where('userId', '==', uid))
      );
      if (!snap.empty) {
        const batch = writeBatch(db);
        for (const d of snap.docs) {
          batch.delete(d.ref);
        }
        await batch.commit();
      }
    }
    await deleteDoc(doc(db, 'users', uid));
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, `users/${uid}`);
  }
}

export async function seedDemoWardrobe(uid: string) {
  const samples: Array<
    Omit<Garment, 'id' | 'userId' | 'wearCount' | 'wearsSinceWash' | 'donationFlag' | 'createdAt' | 'updatedAt'>
  > = [
    {
      name: 'Sky Blue Oxford Button-Down',
      category: 'Shirts',
      subcategory: 'Oxford Shirt',
      primaryColor: 'Sky Blue',
      primaryColorHex: '#88B4E3',
      secondaryColors: ['#FFFFFF'],
      pattern: 'Solid',
      fabricType: 'Oxford Cotton',
      fabricWeight: 'medium',
      formality: 'Business',
      seasons: ['Spring', 'Autumn', 'All-Season'],
      description: 'Sample starter piece — crisp tailored oxford shirt suitable for office and interviews.',
      aiConfidence: 0.96,
      aiSource: 'Optional Sample Capsule',
      status: 'available',
      washAfterWears: 1,
      imageRef: '/src/assets/images/sample_garment_shirt_1795847763371.jpg',
    },
    {
      name: 'Charcoal Pleated Wool Trousers',
      category: 'Trousers',
      subcategory: 'Tailored Trousers',
      primaryColor: 'Charcoal',
      primaryColorHex: '#3B3E47',
      secondaryColors: [],
      pattern: 'Heather',
      fabricType: 'Wool Blend',
      fabricWeight: 'medium',
      formality: 'Business',
      seasons: ['Autumn', 'Winter', 'Spring'],
      description: 'Sample starter piece — structured charcoal pleated trousers.',
      aiConfidence: 0.95,
      aiSource: 'Optional Sample Capsule',
      status: 'available',
      washAfterWears: 2,
      imageRef: '/src/assets/images/sample_garment_trousers_1795847763952.jpg',
    },
    {
      name: 'Midnight Navy Wool Overshirt Jacket',
      category: 'Jackets',
      subcategory: 'Overshirt Jacket',
      primaryColor: 'Midnight Navy',
      primaryColorHex: '#182040',
      secondaryColors: [],
      pattern: 'Solid',
      fabricType: 'Brushed Wool',
      fabricWeight: 'heavy',
      formality: 'Smart Casual',
      seasons: ['Autumn', 'Winter', 'Spring'],
      description: 'Sample starter piece — structured navy outer layer for cool days.',
      aiConfidence: 0.94,
      aiSource: 'Optional Sample Capsule',
      status: 'available',
      washAfterWears: 6,
      imageRef: '/src/assets/images/sample_garment_jacket_1795847764695.jpg',
    },
    {
      name: 'Cream Heavyweight Crewneck Tee',
      category: 'T-shirts',
      subcategory: 'Crewneck Tee',
      primaryColor: 'Cream',
      primaryColorHex: '#EDE4D3',
      secondaryColors: [],
      pattern: 'Solid',
      fabricType: 'Organic Cotton',
      fabricWeight: 'light',
      formality: 'Casual',
      seasons: ['Spring', 'Summer', 'All-Season'],
      description: 'Sample starter piece — breathable heavyweight cream crewneck.',
      aiConfidence: 0.95,
      aiSource: 'Optional Sample Capsule',
      status: 'available',
      washAfterWears: 1,
      imageRef: '/src/assets/images/sample_garment_tee_1795847765083.jpg',
    },
    {
      name: 'White Minimalist Court Sneakers',
      category: 'Shoes',
      subcategory: 'Court Sneakers',
      primaryColor: 'White',
      primaryColorHex: '#F7F7FA',
      secondaryColors: [],
      pattern: 'Solid',
      fabricType: 'Full-Grain Leather',
      fabricWeight: 'medium',
      formality: 'Smart Casual',
      seasons: ['All-Season'],
      description: 'Sample starter piece — clean low-top leather court sneakers.',
      aiConfidence: 0.97,
      aiSource: 'Optional Sample Capsule',
      status: 'available',
      washAfterWears: 0,
      imageRef: '/src/assets/images/sample_garment_shoes_1795847765094.jpg',
    },
  ];

  for (const s of samples) {
    await createGarment(uid, s);
  }
}
