"""Export the local run ledger and embed the final data in an offline companion page."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN_DIR = Path(__file__).resolve().parent


def js(path):
    return (ROOT / path).read_text(encoding='utf-8')


def load(path):
    return json.loads(js(path))


def readrun(folder):
    by_step = {}
    for s in (folder / 'metrics.jsonl').read_text(encoding='utf-8').splitlines():
        if s.strip():
            r = json.loads(s)
            by_step[r['step']] = r
    return [by_step[i] for i in sorted(by_step)]


def readall():
    names = json.loads((GEN_DIR / 'names.json').read_text(encoding='utf-8'))
    with (ROOT / 'analysis/baseline.csv').open(encoding='utf-8') as f:
        old = list(csv.DictReader(f))
    history = load('analysis/history.json')
    for name, k, peak in [('原 5k', 'lr2.4e-3-5000steps-s42', 0.0024), ('原 10k', 'lr1.2e-3-10000steps-s42', 0.0012)]:
        spec = [r for r in old if r['name'] == k]
        pts = [[int(r['step']), float(r['train']), float(r['val64']), None, None] for r in spec]
        draw = [[r['step'], r['val']] for r in history[k]['rows']]
        best = min(pts, key=lambda row: row[2])
        yield dict(
            name=name,
            title='历史检查点 · 24.8 万训练 token',
            unit='BPE',
            params=2937472,
            lr=peak,
            ctx=64,
            step=best[0],
            trained=pts[-1][0] * 512,
            shown='已存最佳',
            val64=best[2],
            val=best[2],
            kind='旧',
            curve=pts,
            draw=draw,
            desc='早期小样本基线权重。散点为单批随机抽取的 512 个目标，实线使用完整验证样本。已保存的最佳步数和末步不一定相同。',
            coverage='完整验证样本 · FP32',
            trainLabel='全训练样本',
            bs=8,
            layers=2,
            width=128,
            heads=4,
            speed=None,
            wall=None,
            seed=42,
        )
    for folder in sorted((ROOT / 'logs').iterdir()):
        name = folder.name
        if not (folder / 'metrics.jsonl').exists() or name == 'pilot':
            continue
        ctrl = name in ['A1', 'A2']
        if not ctrl and not (folder / 'done.json').exists():
            continue
        rows = readrun(folder)
        rec = load(folder / 'config.json')
        if ctrl and (not rows or rows[-1]['step'] != rec['steps']):
            continue
        if not rows:
            continue
        last = rows[-1]
        title, desc = names.get(name, (name, '训练配置和原始日志见 logs/ 目录。'))
        if ctrl:
            best = min((r for r in rows if 'val64' in r), key=lambda r: r['val64'])
            yield dict(
                name=name,
                title=title,
                unit='BPE',
                params=2937472,
                lr=rec['peak'],
                ctx=64,
                step=best['step'],
                trained=last['step'] * 512,
                shown='已存最佳',
                val64=best['val64'],
                val=best['val64'],
                kind='A',
                curve=[[r['step'], r['train_mean500'], r['val64'], None, None] for r in rows if 'val64' in r],
                draw=[[r['step'], r['single_batch_val']] for r in rows if 'single_batch_val' in r],
                desc=desc,
                coverage='完整验证样本 · FP32',
                trainLabel='最近 500 步训练均值',
                bs=8,
                layers=2,
                width=128,
                heads=4,
                wall=last['seconds'],
                speed=None,
                seed=rec['seed'],
            )
            continue
        opt = rec['options']
        t = opt['length']
        isbyte = opt['vocab'] == 257
        tags = ['raw'] + (['ema'] if 'ema_val64' in last else [])
        pick = min(tags, key=lambda k: last[k + '_val64'])
        pts = [
            [r['step'], r.get('train'), r.get('raw_quick'), r.get('ema_quick'), r.get('ema_quick64', r.get('raw_quick64'))]
            for r in rows
            if r['step'] >= max(50, opt['print_every'])
        ]
        if not pts:
            pts = [[last['step'], last.get('train'), last.get('raw_quick'), last.get('ema_quick'), None]]
        speeds = [r['tok_s'] for r in rows if r['step'] >= opt['print_every']]
        yield dict(
            name=name,
            title=title,
            unit='Byte' if isbyte else 'BPE',
            params=rec['params'],
            lr=opt['lr'],
            ctx=t,
            step=last['step'],
            trained=last['tokens'],
            shown='末步 EMA' if pick == 'ema' else '末步原始',
            val64=last[pick + '_val64'],
            val=last.get(pick + f'_val{t}'),
            kind=name[0],
            curve=pts,
            draw=[],
            desc=desc,
            coverage=(f"固定前 {opt['quick']:,} 个目标" if opt['quick'] else '完整验证样本')
            + ' · '
            + ('FP32' if opt['no_amp'] else 'BF16 前向'),
            trainLabel='区间训练均值',
            bs=opt['batch'],
            layers=opt['layers'],
            width=opt['width'],
            heads=opt['heads'],
            wall=(
                last['wall']
                + next(x['wall'] for x in rows if x['step'] == 46000)
                + 580 * 8192 / next(x['tok_s'] for x in rows if x['step'] == 46000)
                if name == 'S1'
                else last['wall']
            ),
            speed=sorted(speeds)[len(speeds) // 2] if speeds else None,
            seed=opt['seed'],
        )


def pack(out_dir: Path, html_path: Path):
    data = list(readall())
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        '实验', '说明', '计分单位', '权重', '参数量', '宽度', '层数', '注意力头',
        '训练窗口', '批量', '随机种子', '学习率峰值', '所选步数', '本轮训练总目标数',
        '完整验证_窗口64', '完整验证_训练窗口', 'PPL_窗口64', '训练秒数', '训练区间吞吐中位数', '用途与差异',
    ]
    with (out_dir / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in data:
            w.writerow(
                [r[k] for k in ('name', 'title', 'unit', 'shown', 'params', 'width', 'layers', 'heads', 'ctx', 'bs', 'seed', 'lr', 'step', 'trained', 'val64', 'val')]
                + [math.exp(r['val64']), r['wall'], r['speed'], r['desc']]
            )
    with (out_dir / 'curves.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['实验', '步数', '计分单位', '窗口', '训练口径', '训练损失', '验证口径', '验证损失', 'EMA验证损失', '附加64窗口损失'])
        for r in data:
            for step, train, raw, ema, short in r['curve']:
                w.writerow([r['name'], step, r['unit'], r['ctx'], r['trainLabel'], train, r['coverage'], raw, ema, short])
            for step, v in r['draw']:
                w.writerow([r['name'], step, r['unit'], 64, '', None, '随机抽样 512 个目标', v, None, None])
    template = (GEN_DIR / 'compare.html').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    assert template.count('__RUNS__') == 1
    html_path.write_text(template.replace('__RUNS__', payload), encoding='utf-8')
    print('Recorded', len(data), 'runs,', len(payload), 'characters ->', out_dir, html_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=ROOT / 'reports')
    p.add_argument('--html', type=Path, default=ROOT / 'docs' / 'index.html')
    a = p.parse_args()
    pack(a.out, a.html)
