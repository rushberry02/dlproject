"""Export the validation winner and a small, portable production runtime."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path, PureWindowsPath
import shutil

import pandas as pd
from data_pipeline import ROOT
from prediction_service import discover_models, read_json, select_best_model


def prepare_deployment():
    selected, spec = select_best_model(discover_models())
    if spec['kind'] == 'legacy':
        raise ValueError('Run compare_models.py before creating a production bundle.')
    output = ROOT / 'deployment' / 'bundle'
    registry = output / 'comparison_results_production'
    # Refuse to mix a previous export with a newly selected artifact.
    if registry.exists():
        raise ValueError('A production bundle already exists. Move deployment/bundle aside before re-exporting.')
    registry.mkdir(parents=True)
    filename = {'xgboost': 'xgboost.json', 'keras': 'ann.keras'}.get(spec['kind'], Path(spec['model']).name)
    deployed_name = 'ANN' if spec['kind'] == 'keras' else spec['name']
    shutil.copy2(spec['model'], registry / filename)
    shutil.copy2(spec['preprocessor'], registry / 'preprocessor.joblib')
    directory = Path(spec['directory'])
    for name in ['validation_metrics.csv', 'test_metrics.csv']:
        frame = pd.read_csv(directory / name)
        frame = frame.loc[frame.model.eq(spec['name'])].copy()
        if frame.empty:
            raise ValueError(f'Missing selected-model metrics in {name}.')
        frame['model'] = deployed_name
        frame.to_csv(registry / name, index=False)
    predictions = pd.read_csv(directory / 'test_predictions.csv')
    predictions = predictions[['source_row_index', 'actual_churn', spec['name'] + '_probability']]
    predictions.rename(columns={spec['name'] + '_probability': deployed_name + '_probability'}).to_csv(registry / 'test_predictions.csv', index=False)
    metadata = read_json(directory / 'run_metadata.json')
    recorded_path = metadata.get('data_path')
    source = Path(recorded_path) if recorded_path else ROOT / 'Churn_Modelling.csv'
    if not source.is_file():
        raise ValueError('Training dataset is required to export SHAP background metadata.')
    # Include source data for the automatic dashboard, plus a distinct training CSV if applicable.
    shutil.copy2(ROOT / 'Churn_Modelling.csv', output / 'Churn_Modelling.csv')
    if source.resolve() == (ROOT / 'Churn_Modelling.csv').resolve():
        data_file = 'Churn_Modelling.csv'
    else:
        data_file = 'training_data/' + source.name
        (output / 'training_data').mkdir(exist_ok=True)
        shutil.copy2(source, output / data_file)
    metadata['data_file'] = data_file
    metadata['data_path'] = data_file
    metadata['data_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    metadata['selected_model'] = deployed_name
    metadata.pop('output_dir', None)
    (registry / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    # Preserve optional dataset overview without shipping 90,000 generated rows.
    report = ROOT / 'data' / 'expanded' / 'quality_report.json'
    if report.is_file():
        summary_dir = output / 'data' / 'expanded'
        summary_dir.mkdir(parents=True, exist_ok=True)
        for name in ['quality_report.json', 'distribution_checks.png', 'correlation_drift.csv']:
            source_report = report.parent / name
            if source_report.is_file():
                shutil.copy2(source_report, summary_dir / name)
    packages = ['numpy', 'pandas', 'scikit-learn', 'scipy', 'joblib', 'streamlit',
                'shap', 'numba', 'llvmlite', 'altair', 'matplotlib']
    requirements = [f'{name}=={version(name)}' for name in packages]
    if spec['kind'] == 'xgboost':
        requirements.append('xgboost-cpu==' + version('xgboost'))
    elif spec['kind'] == 'keras':
        requirements.append('tensorflow-cpu==' + version('tensorflow'))
    (ROOT / 'deployment' / 'requirements.txt').write_text('\n'.join(requirements) + '\n', encoding='utf-8')
    hashes = {str(p.relative_to(output)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in output.rglob('*') if p.is_file()}
    manifest = {'selection_metric': 'validation ROC-AUC', 'selected_model': selected,
                'kind': spec['kind'], 'files': hashes}
    (ROOT / 'deployment' / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Prepared production bundle: {output}')
    print(f'Packaged {len(hashes)} files ({sum(p.stat().st_size for p in output.rglob("*") if p.is_file()):,} bytes).')
    return output


if __name__ == '__main__':
    prepare_deployment()
