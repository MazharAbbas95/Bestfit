import React from 'react';
import {
  ArrowRight,
  Camera,
  CloudSun,
  Layers,
  ShieldCheck,
  Sparkles,
  WashingMachine,
} from 'lucide-react';
import { useBestFit } from '../context/BestFitContext';
import { BestFitLogoMark } from '../components/AppShell';
import { PWAInstallButton } from '../components/PWAInstallButton';

const workflowSteps = [
  {
    number: '01',
    Icon: Camera,
    title: 'Build your digital closet',
    description:
      'Add garments by photo. AI can suggest category, color, pattern, fabric, season, formality, and care details for you to review before saving.',
  },
  {
    number: '02',
    Icon: WashingMachine,
    title: 'Keep availability up to date',
    description:
      'Track pieces as Available, In-Wash, In-Cleaning, or Archived. Wear counts and configurable wash rules help keep your closet useful.',
  },
  {
    number: '03',
    Icon: Sparkles,
    title: 'Ask for a look',
    description:
      'Choose an occasion, dress code, and mood. The AI stylist ranks up to three complete outfits from available pieces when your closet has a suitable combination.',
  },
];

const featureCards = [
  {
    id: 'catalog',
    Icon: Camera,
    title: 'Photo-assisted catalog',
    description:
      'Create garment records with images and editable attributes. Review model suggestions instead of treating image predictions as guaranteed facts.',
  },
  {
    id: 'stylist-feature',
    Icon: Sparkles,
    title: 'Model-ranked outfits',
    description:
      'Cloudflare Workers AI considers your selected occasion, dress code, mood, preferences, and optional weather context. It selects from your available wardrobe; scores are model-generated guidance.',
  },
  {
    id: 'laundry',
    Icon: WashingMachine,
    title: 'Laundry lifecycle',
    description:
      'Move garments between Available, In-Wash, In-Cleaning, and Archived. Set wash thresholds and keep wear history attached to each item.',
  },
  {
    id: 'weather-feature',
    Icon: CloudSun,
    title: 'Weather-aware planning',
    description:
      'Use current weather to inform outfit layering, or switch to weather-independent mode when you do not want weather included.',
  },
  {
    id: 'skin-feature',
    Icon: ShieldCheck,
    title: 'Optional color guidance',
    description:
      'A camera-based undertone estimate can inform color suggestions. Use indirect daylight, treat the estimate as uncertain, and keep manual override in control.',
  },
  {
    id: 'analytics',
    Icon: Layers,
    title: 'Wardrobe insights',
    description:
      'Explore wear history, frequently used pieces, and category or color balance based on the garments and activity you record.',
  },
];

export const LandingPage: React.FC = () => {
  const { user, signInWithGoogle, navigate } = useBestFit();

  return (
    <div className="min-h-screen bg-[#F5F4F7] text-[#101329]">
      {/* Strict 3-Zone Top Bar */}
      <header className="sticky top-0 z-30 bg-white/90 backdrop-blur-md border-b border-[#101329]/8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-8">
          <button onClick={() => navigate('/')} className="cursor-pointer">
            <BestFitLogoMark />
          </button>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-[#9292A2]">
            <a href="#how-it-works" className="hover:text-[#101329] transition-colors whitespace-nowrap shrink-0">
              How It Works
            </a>
            <a href="#features" className="hover:text-[#101329] transition-colors whitespace-nowrap shrink-0">
              Features
            </a>
            <a href="#ai-and-data" className="hover:text-[#101329] transition-colors whitespace-nowrap shrink-0">
              AI &amp; Data
            </a>
            <a href="#privacy" className="hover:text-[#101329] transition-colors whitespace-nowrap shrink-0">
              Privacy
            </a>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <PWAInstallButton variant="topbar" />
            {user ? (
              <button
                onClick={() => navigate('/dashboard')}
                className="px-4 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Open Dashboard
              </button>
            ) : (
              <button
                onClick={() => navigate('/login')}
                className="px-4 py-2 rounded-xl bg-[#101329] text-white text-xs font-semibold hover:bg-[#171A32] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Sign In
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Hero Split */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-10 pb-16 lg:pt-14 lg:pb-20">
        <div className="grid lg:grid-cols-12 gap-8 lg:gap-10 items-stretch">
          <div className="lg:col-span-6 flex flex-col justify-center space-y-6">
            <p className="text-sm font-medium text-[#9292A2]">
              Personal wardrobe · Laundry tracking · AI-assisted styling
            </p>
            <h1 className="font-display text-4xl sm:text-5xl font-extrabold tracking-tight text-[#101329] leading-[1.08] [text-wrap:balance]">
              Know what you own. Know what is available. Decide what to wear.
            </h1>
            <p className="text-base sm:text-lg text-[#9292A2] leading-relaxed max-w-xl">
              Build a catalog of your own garments, keep availability and wear history current, and
              ask an AI stylist to rank up to three complete outfits for your occasion and mood.
              You review the recommendations and make the final call.
            </p>
            <div className="flex flex-wrap items-center gap-3 pt-2">
              {user ? (
                <button
                  onClick={() => navigate('/dashboard')}
                  className="inline-flex items-center gap-2 px-6 py-3.5 rounded-2xl bg-[#101329] text-white text-sm font-semibold hover:bg-[#171A32] transition-colors cursor-pointer"
                >
                  <span>Go to My Wardrobe</span>
                  <ArrowRight className="w-4 h-4 text-[#C89BE8]" />
                </button>
              ) : (
                <button
                  onClick={signInWithGoogle}
                  className="inline-flex items-center gap-2 px-6 py-3.5 rounded-2xl bg-[#101329] text-white text-sm font-semibold hover:bg-[#171A32] transition-colors cursor-pointer"
                >
                  <span>Get Started with Google</span>
                  <ArrowRight className="w-4 h-4 text-[#C89BE8]" />
                </button>
              )}
              <button
                onClick={() => navigate('/register')}
                className="inline-flex items-center gap-2 px-5 py-3.5 rounded-2xl bg-white border border-[#101329]/12 text-sm font-semibold text-[#101329] hover:bg-[#E5D5F0]/30 transition-colors cursor-pointer"
              >
                Create Account
              </button>
              <a
                href="#how-it-works"
                className="inline-flex items-center gap-2 px-4 py-3.5 text-sm font-semibold text-[#101329] hover:text-[#5D4A72] transition-colors"
              >
                See how it works
                <ArrowRight className="w-4 h-4" />
              </a>
            </div>
          </div>

          <div className="lg:col-span-6">
            <div className="relative h-full min-h-[340px] lg:min-h-[460px] rounded-3xl overflow-hidden bg-[#101329] shadow-sm">
              <img
                src="/src/assets/images/hero_wardrobe_studio_1795847763305.jpg"
                alt="Curated BestFit minimalist smart wardrobe studio"
                referrerPolicy="no-referrer"
                className="w-full h-full object-cover"
              />
            </div>
          </div>
        </div>
      </section>

      {/* Dark Navy AI Studio Showcase inspired by Reference Image */}
      <section id="stylist" className="bg-[#101329] text-white py-16 lg:py-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-5 space-y-5">
              <div className="w-12 h-12 rounded-2xl bg-[#C89BE8] text-[#101329] flex items-center justify-center">
                <Camera className="w-6 h-6" />
              </div>
              <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight [text-wrap:balance]">
                Bring your real wardrobe into focus.
              </h2>
              <p className="text-sm sm:text-base text-white/75 leading-relaxed">
                Add your own pieces, review suggested garment details, and keep each item's
                availability current. Outfit recommendations are built from your catalog—not a
                store catalog—and you stay in control of what to save or wear.
              </p>
              <div className="grid grid-cols-2 gap-4 pt-2 border-t border-white/10">
                <div>
                  <p className="font-mono-num text-lg sm:text-xl font-bold text-[#C89BE8]">Your closet</p>
                  <p className="text-xs text-white/65 mt-1">Recommendations use available garment IDs</p>
                </div>
                <div>
                  <p className="font-mono-num text-lg sm:text-xl font-bold text-[#C89BE8]">AI guidance</p>
                  <p className="text-xs text-white/65 mt-1">Scores are model estimates, not guarantees</p>
                </div>
              </div>
            </div>

            <div className="lg:col-span-7 grid grid-cols-2 sm:grid-cols-4 gap-4">
              {[
                {
                  src: '/src/assets/images/sample_garment_shirt_1795847763371.jpg',
                  title: 'Oxford Shirt',
                  meta: 'Sky Blue · Business',
                },
                {
                  src: '/src/assets/images/sample_garment_trousers_1795847763952.jpg',
                  title: 'Pleated Trousers',
                  meta: 'Charcoal · Business',
                },
                {
                  src: '/src/assets/images/sample_garment_jacket_1795847764695.jpg',
                  title: 'Wool Overshirt',
                  meta: 'Navy · Smart Casual',
                },
                {
                  src: '/src/assets/images/sample_garment_shoes_1795847765094.jpg',
                  title: 'Court Sneakers',
                  meta: 'White · All-Season',
                },
              ].map((item) => (
                <div
                  key={item.title}
                  className="bg-[#171A32] rounded-2xl p-3 border border-white/10 flex flex-col"
                >
                  <div className="aspect-square rounded-xl bg-[#F5F4F7] overflow-hidden mb-3">
                    <img
                      src={item.src}
                      alt={item.title}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-contain"
                    />
                  </div>
                  <p className="text-xs font-semibold text-white truncate">{item.title}</p>
                  <p className="text-[11px] text-[#9292A2] truncate mt-0.5">{item.meta}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section id="how-it-works" className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 lg:py-20">
        <div className="max-w-2xl mb-9 space-y-3">
          <p className="text-xs uppercase tracking-[0.18em] font-bold text-[#7D628F]">
            A practical workflow
          </p>
          <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight">
            From closet inventory to a considered outfit.
          </h2>
          <p className="text-sm sm:text-base text-[#9292A2] leading-relaxed">
            BestFit works best when your saved garments and laundry status reflect what you can
            actually wear today.
          </p>
        </div>
        <div className="grid md:grid-cols-3 gap-5">
          {workflowSteps.map(({ number, Icon, title, description }) => (
            <article
              key={number}
              className="relative bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4"
            >
              <div className="flex items-center justify-between">
                <div className="w-11 h-11 rounded-2xl bg-[#E5D5F0]/55 text-[#101329] flex items-center justify-center">
                  <Icon className="w-5 h-5" />
                </div>
                <span className="font-mono-num text-sm font-bold text-[#B8A3C5]">{number}</span>
              </div>
              <div className="space-y-2">
                <h3 className="font-display text-lg font-bold">{title}</h3>
                <p className="text-sm text-[#9292A2] leading-relaxed">{description}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Core Modules Grid */}
      <section id="features" className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16">
        <div className="max-w-2xl mb-9 space-y-3">
          <p className="text-xs uppercase tracking-[0.18em] font-bold text-[#7D628F]">
            What you can do
          </p>
          <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight">
            Useful tools for the whole wardrobe.
          </h2>
        </div>
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5">
          {featureCards.map(({ id, Icon, title, description }) => (
            <article
              id={id}
              key={id}
              className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4"
            >
              <div className="w-11 h-11 rounded-2xl bg-[#F0E8F5] text-[#101329] flex items-center justify-center">
                <Icon className="w-5 h-5" />
              </div>
              <div className="space-y-2">
                <h3 className="font-display text-lg font-bold">{title}</h3>
                <p className="text-sm text-[#9292A2] leading-relaxed">{description}</p>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section id="ai-and-data" className="bg-white border-y border-[#101329]/8 py-16 lg:py-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl mb-9 space-y-3">
            <p className="text-xs uppercase tracking-[0.18em] font-bold text-[#7D628F]">
              How the system works
            </p>
            <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight">
              AI where it helps. Your judgment where it matters.
            </h2>
            <p className="text-sm sm:text-base text-[#9292A2] leading-relaxed">
              BestFit combines account-based wardrobe storage, image-processing tools, and
              server-side AI services. Each part has a specific job; the stylist does not silently
              substitute a scripted ranking when its model is unavailable.
            </p>
          </div>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              {
                title: 'Cloudflare Workers AI',
                description:
                  'Suggest garment attributes from photos and select outfit combinations from wardrobe metadata. Predictions and scores can be wrong, so review them.',
              },
              {
                title: 'Image processing',
                description:
                  'Browser canvas, OpenCV, and local ML components support garment isolation and color/category workflows.',
              },
              {
                title: 'Firebase',
                description:
                  'Authentication and Firestore store wardrobe records under the signed-in account. Protected saves require a verified account.',
              },
              {
                title: 'Weather services',
                description:
                  'Current weather can add context to outfit planning. Open-Meteo is used by default; OpenWeather is optional.',
              },
            ].map((item) => (
              <article
                key={item.title}
                className="rounded-2xl bg-[#F5F4F7] p-5 space-y-2"
              >
                <h3 className="font-semibold text-sm">{item.title}</h3>
                <p className="text-xs text-[#9292A2] leading-relaxed">{item.description}</p>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section id="privacy" className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 lg:py-20">
        <div className="grid lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-4 space-y-4">
            <div className="w-11 h-11 rounded-2xl bg-[#E5D5F0]/55 flex items-center justify-center">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <h2 className="font-display text-3xl font-bold tracking-tight">
              Clear boundaries. You stay in control.
            </h2>
            <p className="text-sm text-[#9292A2] leading-relaxed">
              BestFit is a planning assistant, not an authority on fit, care, or personal color.
              Review AI suggestions and change them whenever they do not match your real garment.
            </p>
          </div>
          <div className="lg:col-span-8 grid sm:grid-cols-2 gap-4">
            <article className="rounded-2xl bg-white border border-[#101329]/8 p-5 space-y-2">
              <h3 className="font-semibold text-sm">Wardrobe and outfit data</h3>
              <p className="text-xs text-[#9292A2] leading-relaxed">
                Saved garments and outfits are associated with your account. Outfit ranking sends
                garment details to the configured AI service, not garment photos.
              </p>
            </article>
            <article className="rounded-2xl bg-white border border-[#101329]/8 p-5 space-y-2">
              <h3 className="font-semibold text-sm">Garment photos</h3>
              <p className="text-xs text-[#9292A2] leading-relaxed">
                Photos can be analyzed to suggest item attributes and are attached to a garment
                record when you save it. Confirm uncertain details before relying on them.
              </p>
            </article>
            <article className="rounded-2xl bg-white border border-[#101329]/8 p-5 space-y-2">
              <h3 className="font-semibold text-sm">Skin undertone estimate</h3>
              <p className="text-xs text-[#9292A2] leading-relaxed">
                The optional selfie estimate is sensitive to lighting. Use indirect daylight, treat
                it as a suggestion, and use the manual override. Raw selfie images are not stored
                by the BestFit server.
              </p>
            </article>
            <article className="rounded-2xl bg-white border border-[#101329]/8 p-5 space-y-2">
              <h3 className="font-semibold text-sm">Model availability</h3>
              <p className="text-xs text-[#9292A2] leading-relaxed">
                Outfit generation requires a configured AI service and enough available garments
                for a complete look. If the service is offline, BestFit reports it rather than
                presenting a deterministic ranking as an AI prediction.
              </p>
            </article>
          </div>
        </div>
      </section>

      <section className="bg-[#101329] text-white">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12 sm:py-14 flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="space-y-2 max-w-2xl">
            <h2 className="font-display text-2xl sm:text-3xl font-bold">
              Start with the clothes you already own.
            </h2>
            <p className="text-sm text-white/65">
              Add a few garments, mark what is available, and explore the tools at your own pace.
            </p>
          </div>
          <button
            onClick={() => (user ? navigate('/dashboard') : navigate('/register'))}
            className="inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-[#C89BE8] text-[#101329] text-sm font-bold hover:bg-[#E5D5F0] transition-colors cursor-pointer shrink-0"
          >
            {user ? 'Open My Wardrobe' : 'Create Your Account'}
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </section>

      <footer className="border-t border-[#101329]/10 bg-white">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-[#9292A2]">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-[#101329]" />
            <span>Private, per-account isolated wardrobes · BestFit</span>
          </div>
          <div className="flex items-center gap-5">
            <button onClick={() => navigate('/login')} className="hover:text-[#101329] cursor-pointer">
              Sign In
            </button>
            <button onClick={() => navigate('/register')} className="hover:text-[#101329] cursor-pointer">
              Register
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
};
