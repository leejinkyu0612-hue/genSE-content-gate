# -*- coding: utf-8 -*-
"""Figures for the manuscript (vector PDF + 600 dpi PNG). Editable code.
Fig1 study design; Fig2 altered rate by system x condition x language; Fig3 dOVRL vs IER; Fig4 gate ROC + coverage-risk."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RES = os.environ.get('SE_RESULTS', 'results')
OUT = os.environ.get('SE_FIGS', 'figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03})
SYS = ['dfn3', 're_denoise', 're_enhance', 'voicefixer']
LAB = {'null': 'Null control', 'dfn3': 'DeepFilterNet3', 're_denoise': 'RE denoiser', 're_enhance': 'RE enhancer', 'voicefixer': 'VoiceFixer'}
COL = {'null': '#9e9e9e', 'dfn3': '#2c7fb8', 're_denoise': '#7fcdbb', 're_enhance': '#d95f0e', 'voicefixer': '#fdae6b'}
CONDL = {'C0': 'Clean', 'N': 'Noise', 'R': 'Reverb', 'B': 'Band-limited'}

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf')); fig.savefig(os.path.join(OUT, name + '.png'), dpi=600); plt.close(fig)

def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis('off')
    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.0', fc=fc, ec='#444', lw=0.7))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7.2, linespacing=1.3)
    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8, lw=0.8, color='#444', shrinkA=1, shrinkB=1))
    box(0.5, 16, 13.5, 14, 'FLEURS dev\nen_us, ko_kr\n30 utterances\nper language', '#f2f2f2')
    box(17, 12, 16, 22, 'Degradation\n\nC0 clean\nN noise + babble\nR reverberation\nB band limitation', '#f2f2f2')
    box(37, 31, 21, 11, 'Discriminative\nDeepFilterNet3\nRE denoiser', '#deebf7')
    box(37, 17, 21, 11, 'Generative\nRE enhancer\nVoiceFixer', '#fee6ce')
    box(37, 3, 21, 11, 'Null control\n1 ms delay, \u22121 dB', '#eeeeee')
    box(62, 31, 18, 11, 'Judge ASR\n(large-v3-turbo)\nIER vs reference', '#f2f2f2')
    box(62, 17, 18, 11, 'DNSMOS P.835\n\u0394OVRL', '#f2f2f2')
    box(62, 3, 18, 11, 'Gate ASR (small)\nd(x, y)', '#f2f2f2')
    box(84, 8, 15.5, 29, 'Acceptance\npolicies\n\nP0 accept all\nP1 max OVRL\nP2 \u0394OVRL > 0\nP3 gate d \u2264 \u03c4', '#e5f5e0')
    arr(14.3, 23, 16.7, 23)
    for y in (36.5, 22.5, 8.5): arr(33.3, 23, 36.7, y)
    for y in (36.5, 22.5, 8.5): arr(58.3, 22.5, 61.7, y)
    for y in (36.5, 22.5, 8.5): arr(80.3, y, 83.7, 22.5)
    save(fig, 'Fig1_design')
def fig2(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    conds = ['C0', 'N', 'R', 'B']; systems = ['null'] + SYS; w = 0.16
    rng = np.random.default_rng(1)
    for ax, lang, title in zip(axes, ['en', 'ko'], ['English', 'Korean']):
        for k, s in enumerate(systems):
            m, lo, hi = [], [], []
            for c in conds:
                g = df[(df.lang == lang) & (df.cond == c) & (df.system == s)]
                v = g['alt_10'].to_numpy(); m.append(v.mean() * 100 if len(v) else np.nan)
                bs = [rng.choice(v, len(v)).mean() * 100 for _ in range(1000)] if len(v) else [np.nan]
                lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
            x = np.arange(4) + (k - 2) * w
            m = np.array(m); ax.bar(x, m, w, color=COL[s], ec='#333', lw=0.4, label=LAB[s])
            ax.errorbar(x, m, yerr=[m - np.array(lo), np.array(hi) - m], fmt='none', ecolor='#333', elinewidth=0.6, capsize=1.5)
        ax.set_xticks(np.arange(4)); ax.set_xticklabels([CONDL[c] for c in conds]); ax.set_title(('(a) ' if lang == 'en' else '(b) ') + title, loc='left', fontweight='bold')
        ax.set_ylim(0, 100); ax.grid(axis='y', lw=0.3, alpha=0.6)
    axes[0].set_ylabel('Flagged outputs (%)\n(IER \u2265 0.10)')
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.07), frameon=False)
    save(fig, 'Fig2_altered_rate')

def fig3(df):
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharex=True, sharey=True)
    for pi, (ax, s) in enumerate(zip(axes, SYS)):
        g = df[df.system == s]
        for lang, mk in (('en', 'o'), ('ko', '^')):
            gg = g[g.lang == lang]
            ax.scatter(gg['d_OVRL'], gg['ier'] * 100, s=9, marker=mk, c=COL[s], ec='#333', lw=0.25, alpha=0.85, label='English' if lang == 'en' else 'Korean')
        ax.axhline(10, color='#b22222', lw=0.7, ls='--'); ax.axvline(0, color='#555', lw=0.6)
        n_q = int(((g['d_OVRL'] > 0) & (g['ier'] >= 0.10)).sum())
        ax.set_title(f'({chr(97+pi)}) {LAB[s]}', fontsize=8.5, loc='left', fontweight='bold'); ax.text(0.04, 0.96, f'\u0394OVRL>0 & flagged\n{n_q}/{len(g)}', transform=ax.transAxes, va='top', ha='left', fontsize=7.2, bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#999', lw=0.5))
        ax.grid(lw=0.3, alpha=0.5)
    axes[0].set_ylabel('IER (%)'); fig.supxlabel('\u0394OVRL (DNSMOS P.835, output \u2212 input)', fontsize=9, y=-0.02)
    h3, l3 = axes[-1].get_legend_handles_labels(); fig.legend(h3, l3, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.16), handletextpad=0.2)
    save(fig, 'Fig3_quality_vs_ier')

def fig4(df):
    from sklearn.metrics import roc_curve
    enh = df[(df.system != 'null') & df.gate_d.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    for col, lab, ls in (('gate_d', 'Gate ASR: small', '-'), ('gate_d_base', 'Gate ASR: base', '--')):
        if col in enh and enh[col].notna().all():
            f, t, _ = roc_curve(enh['alt_10'], enh[col]); ax.plot(f, t, ls, color='#333', lw=1.1, label=lab)
    f, t, _ = roc_curve(enh['alt_10'], -enh['d_OVRL']); ax.plot(f, t, ':', color='#d95f0e', lw=1.2, label='Quality-based (low \u0394OVRL)')
    ax.plot([0, 1], [0, 1], color='#bbb', lw=0.6); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
    ax.set_title('(a) Detecting flagged outputs', loc='left', fontweight='bold'); ax.legend(frameon=True, framealpha=0.95, edgecolor='#bbb', loc='center right', bbox_to_anchor=(1.0, 0.45))
    ax = axes[1]
    taus = np.linspace(0, 1, 101)
    cov = [(enh.gate_d <= t).mean() * 100 for t in taus]; risk = [enh[enh.gate_d <= t]['alt_10'].mean() * 100 if (enh.gate_d <= t).any() else np.nan for t in taus]
    ax.plot(cov, risk, '-', color='#333', lw=1.1, label='Gate (\u03c4 varied)')
    for t, mk in ((0.10, 'o'), (0.20, 's')):
        sel = enh.gate_d <= t; ax.plot(sel.mean() * 100, enh[sel]['alt_10'].mean() * 100, mk, color='#333', ms=4); ax.annotate(f'\u03c4={t:.2f}', (sel.mean() * 100, enh[sel]['alt_10'].mean() * 100), xytext=(5, 3), textcoords='offset points', fontsize=7.5)
    p2 = enh.d_OVRL > 0; ax.plot(p2.mean() * 100, enh[p2]['alt_10'].mean() * 100, 'D', color='#d95f0e', ms=5, label='P2: \u0394OVRL > 0')
    ax.plot(100, enh['alt_10'].mean() * 100, 'v', color='#777', ms=5, label='P0: accept all')
    ax.set_xlabel('Coverage: outputs accepted (%)'); ax.set_ylabel('Flagged among accepted (%)'); ax.set_title('(b) Coverage\u2013risk trade-off', loc='left', fontweight='bold'); ax.legend(frameon=False, loc='upper left')
    ax.set_xlim(0, 102); ax.set_ylim(bottom=0)
    save(fig, 'Fig4_gate')

if __name__ == '__main__':
    fig1()
    p = os.path.join(RES, 'per_clip.csv')
    if os.path.exists(p):
        df = pd.read_csv(p, keep_default_na=False, na_values=[''])
        fig2(df); fig3(df)
        if 'gate_d' in df: fig4(df)
    print('figures ->', OUT)









