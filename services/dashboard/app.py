from flask import Flask, render_template, send_from_directory, request
import pandas as pd, os, glob, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_SIMS = ROOT / 'data' / 'sims'
RESULTS = ROOT / 'results'

app = Flask(__name__, template_folder='templates', static_folder='static')

@app.route('/')
def index():
    # list available scenarios
    sims = []
    for p in DATA_SIMS.glob('*'):
        if p.is_dir():
            sims.append(p.name)
    # read batch summary csv if exists
    csv_path = RESULTS / 'batch_summary.csv'
    df = None
    if csv_path.exists():
        df = pd.read_csv(str(csv_path))
        # compute simple aggregates
        try:
            avg_base = df['baseline_mean_reward'].mean()
            avg_adv = df['adv_mean_reward'].mean()
        except Exception:
            avg_base = None; avg_adv = None
    else:
        avg_base = avg_adv = None
    return render_template('index.html', sims=sims, avg_base=avg_base, avg_adv=avg_adv)

@app.route('/scenario/<name>')
def scenario_view(name):
    sim_dir = DATA_SIMS / name
    image_url = None
    if sim_dir.exists():
        img = sim_dir / 'state_map.png'
        if img.exists():
            image_url = f'/static/{name}_state_map.png'
            # copy to static if not exists or newer
            static_dir = Path(__file__).resolve().parents[2] / 'dashboard' / 'static'
            static_dir.mkdir(parents=True, exist_ok=True)
            dst = static_dir / f'{name}_state_map.png'
            if (not dst.exists()) or dst.stat().st_mtime < img.stat().st_mtime:
                import shutil
                shutil.copy(str(img), str(dst))
    return render_template('scenario.html', name=name, image_url=image_url)

@app.route('/static/<path:filename>')
def static_files(filename):
    static_dir = Path(__file__).resolve().parents[2] / 'dashboard' / 'static'
    return send_from_directory(str(static_dir), filename)


@app.route('/plot/data')
def plot_data():
    csv_path = RESULTS / 'batch_summary.csv'
    if not csv_path.exists():
        return {"iter": [], "base": [], "adv": []}
    import pandas as pd
    df = pd.read_csv(str(csv_path))
    return {
        "iter": df['iteration'].tolist(),
        "base": df['baseline_mean_reward'].tolist(),
        "adv": df['adv_mean_reward'].tolist()
    }

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8050, debug=True)
