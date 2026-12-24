# Clean inference timing of U-KAN vs its MLP variant (patched --no_kan), batch 1, 256x256, unshared T4.
import os, re, subprocess, sys, json
subprocess.run('pip install -q albumentations==1.3.1 qudida --no-deps && pip install -q medpy tensorboardX', shell=True)
REPO = '/kaggle/temp/U-KAN'; SEG = REPO + '/Seg_UKAN'
if not os.path.exists(SEG):
    subprocess.run(f'git clone -q https://github.com/CUHK-AIM-Group/U-KAN.git {REPO} && cd {REPO} && git checkout -q b20bf63490f01ba45cc2c18834bc0c4975c12715', shell=True, check=True)
src = open(SEG + '/archs.py').read()
src, n = re.subn(r'(drop=drop_rate, drop_path=dpr\[\d\], norm_layer=norm_layer)', r'\1, no_kan=no_kan', src)
assert n == 4
open(SEG + '/archs.py', 'w').write(src + "\n__all__ = ['UKAN']\n")
sys.path.insert(0, SEG)
import torch, archs
dev = torch.device('cuda')
res = {'gpu': torch.cuda.get_device_name(0)}
for name, nk in (('U-KAN', False), ('MLP variant', True)):
    m = archs.UKAN(1, 3, False, embed_dims=[128, 160, 256], no_kan=nk).to(dev).eval()
    x = torch.randn(1, 3, 256, 256, device=dev)
    with torch.no_grad():
        for _ in range(50): m(x)
        times = []
        for rep in range(5):
            torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
            for _ in range(200): m(x)
            e.record(); torch.cuda.synchronize(); times.append(s.elapsed_time(e) / 200)
    res[name] = {'params_M': round(sum(p.numel() for p in m.parameters()) / 1e6, 3),
                 'ms_per_image_mean': round(sum(times) / len(times), 2), 'ms_per_image_min': round(min(times), 2),
                 'images_per_s': round(1000 / (sum(times) / len(times)), 1)}
    print(name, res[name], flush=True)
json.dump(res, open('/kaggle/working/inference_timing.json', 'w'), indent=2)
