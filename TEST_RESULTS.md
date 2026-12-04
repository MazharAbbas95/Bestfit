# TEST RESULTS

## Frontend

Command: `npm test`

- 3 test files
- 25 tests passed

Command: `npm run lint`

- TypeScript check passed

Command: `npm run build`

- Vite production build passed
- Main JS chunk warning: 1.509 MB uncompressed

## Python

Command: `python -m pytest -q`

- 14 tests passed
- 128.57 seconds
- Existing scikit-learn/XGBoost future/deprecation warnings

## ML/artifact verification

- Color joblib loaded as sklearn Pipeline
- Expression joblib loaded as sklearn Pipeline
- Color classes: 13
- Expression classes: 7
- Synthetic blue color prediction returned Blue / Denim Blue / 99.51% confidence
- Express synthetic HTTP call returned custom ML fields
- Blank face expression request returned no face

## Untested

- Camera hardware/browser permissions
- Authenticated Firebase writes and reads
- Live weather
- Real face expressions
- Real garment segmentation ground truth
- Rembg
- Production deployment
