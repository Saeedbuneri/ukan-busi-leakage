"""
Build a self-contained Kaggle script kernel for the U-KAN gap study.

  python build_kernel.py --slug ukan-gap-s2981 --plan plan.json [--continue_from msaeedbuneri/ukan-gap-s2981]

plan.json: {"epochs": 400, "max_hours": 11.0, "num_workers": 2,
            "runs": [{"name": "...", "seed": 2981, "gpu": 0, "split": "busi_clean_split_seed2981.json",
                      "extra": "--aug base"}, ...]}
The kernel folder is written to kernels/<slug>/ (runner .py + kernel-metadata.json); push it with
  kaggle kernels push -p kernels/<slug>
"""
import argparse, base64, glob, json, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slug', required=True)
    ap.add_argument('--plan', required=True)
    ap.add_argument('--user', default='msaeedbuneri')
    ap.add_argument('--continue_from', default=None, help='kernel whose output holds unfinished runs')
    a = ap.parse_args()

    plan = json.load(open(a.plan))
    payload = {'train.py': open(os.path.join(ROOT, 'code', 'train.py'), encoding='utf-8').read(),
               'eval_test.py': open(os.path.join(ROOT, 'code', 'eval_test.py'), encoding='utf-8').read()}
    for p in glob.glob(os.path.join(ROOT, 'splits', '*.json')):
        payload['splits/' + os.path.basename(p)] = open(p, encoding='utf-8').read()
    blob = base64.b64encode(zlib.compress(json.dumps(payload).encode(), 9)).decode()

    src = open(os.path.join(HERE, 'runner_template.py'), encoding='utf-8').read()
    src = src.replace('__PLAN__', json.dumps(plan)).replace('__PAYLOAD__', blob)

    out = os.path.join(HERE, 'kernels', a.slug)
    os.makedirs(out, exist_ok=True)
    code_file = a.slug + '.py'
    with open(os.path.join(out, code_file), 'w', encoding='utf-8', newline='\n') as f:
        f.write(src)
    meta = {
        'id': f'{a.user}/{a.slug}', 'title': a.slug, 'code_file': code_file,
        'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': True, 'enable_tpu': False, 'enable_internet': True,
        'dataset_sources': ['aryashah2k/breast-ultrasound-images-dataset'],
        'kernel_sources': [a.continue_from] if a.continue_from else [],
        'competition_sources': [], 'model_sources': [],
        'machine_shape': 'NvidiaTeslaT4',
    }
    json.dump(meta, open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=2)
    print('built', out, '| runs:', [r['name'] for r in plan['runs']], '| payload KB:', len(blob) // 1024)


if __name__ == '__main__':
    main()
