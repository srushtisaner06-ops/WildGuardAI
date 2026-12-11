
import json

with open('evaluation_results.json', encoding='utf-8') as f:
    d = json.load(f)

print('Top-level keys:', list(d.keys()))

v = d['validation']

print('Final model:', v['final_model']['name'])

print('Validation sections:', len(v))

print(
    'Bootstrap comparisons:',
    len(v['model_comparison_bootstrap']['comparisons'])
)

print(
    'Models in band comparison:',
    list(v['oof_band_comparison'].keys())
)

print(
    'Folds:', len(v['spatial_cv']['folds']),
    '| Weather cells:', len(v['spatial_cv']['cells'])
)

print(
    'Score is calibrated probability?',
    d['interpretation']['score_is_calibrated_probability']
)

print(
    'XGB OOF band rates:',
    [round(b['high_fire_rate'], 3)
     for b in d['band_validation_oof_xgb']]
)

print(
    'Map (in-sample) band rates:',
    [round(b['high_fire_rate'], 3)
     for b in d['band_validation_map_INSAMPLE']]
)
