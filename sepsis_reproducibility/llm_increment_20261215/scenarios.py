"""Build 6 wholly synthetic cases and a finite lookup table from trusted local weights.

Usage: python scenarios.py TRUSTED_PKL GGUF NEW_JSON
Use only a pickle you trust and produced or verified independently. Neither a
clinical data file nor a network service is used. Every variation keeps all
other inputs, including the fictional text and its adjustment, fixed. This is
an input sensitivity demonstration, not a physiological simulation.
"""
from itertools import product
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
import example
from baseline import old
import frozen

FIELDS = {
    "age": [45, 65, 78, 85],
    "map_median_6h": [60, 72, 84],
    "hr_median_6h": [85, 105, 120],
    "rr_median_6h": [18, 23, 29],
    "mv_lactate_last": [None, 1.2, 2.3, 3.6, 5.5],
}
KEYS = [group+"_"+topic for group in ("rule", "vector")
        for topic in ("source", "pathogen", "response")]


def vary(values, coords):
    result = dict(values)
    result.update(zip(FIELDS, coords))
    last = result["mv_lactate_last"]
    if last is None:
        for key in ("mv_lactate_last", "mv_lactate_max", "mv_lactate_delta"):
            result.pop(key, None)
    else:
        result.update(mv_lactate_max=max(3.6, last), mv_lactate_delta=round(last - 3.6, 8))
    return result


def profile(coords, extremes, sat, temp, creat, platelets, wbc, bun, ph, fio2, abx):
    mm, hm, rm = extremes
    _, m, h, r, _ = coords
    assert mm <= min(FIELDS["map_median_6h"])
    assert hm >= max(FIELDS["hr_median_6h"]) and rm >= max(FIELDS["rr_median_6h"])
    assert sat[1] <= sat[0] and temp[0] <= temp[1] and creat[0] <= creat[1]
    assert platelets[1] <= platelets[0] and bun[0] <= bun[1] and ph[1] <= ph[0] and fio2[0] <= fio2[1]
    return vary(dict(
        spo2_median_6h=sat[0], temp_c_median_6h=temp[0], map_min_24h=mm, spo2_min_24h=sat[1],
        hr_max_24h=hm, rr_max_24h=rm, temp_c_max_24h=temp[1], mv_map_min=mm,
        mv_spo2_min=sat[1], mv_hr_max=hm, mv_rr_max=rm, mv_temp_c_max=temp[1],
        mv_creatinine_last=creat[0], mv_creatinine_max=creat[1], mv_platelets_last=platelets[0],
        mv_platelets_min=platelets[1], mv_wbc_last=wbc, mv_bun_last=bun[0], mv_bun_max=bun[1],
        mv_arterial_ph_last=ph[0], mv_arterial_ph_min=ph[1], mv_fio2_late=fio2[0],
        mv_fio2_max=fio2[1], mv_hr_late=h, mv_spo2_late=sat[0], mv_rr_late=r,
        mv_map_late=m, abx_first_h=0, abx_items_n=abx), coords)


def cases():
    yield ("疑似肺炎", "血培养提示革兰阳性球菌，吸氧需求增加。第 23 小时的好转记录到第 25 小时才可见，评分时排除。",
           example.VALUES, example.NOTE)
    yield ("泌尿系感染", "疑似肾盂肾炎，尿培养初报革兰阴性杆菌。补液后血压改善，随后停用升压药。",
           profile((45,84,85,18,1.2), (59,124,29), (98,94), (37.2,39.1), (0.9,1.2),
                   (212,201), 12.5, (17,22), (7.41,7.33), (0.21,0.28), 1),
           [(2,2.5,"Suspected pyelonephritis with flank pain."),
            (5,6,"Blood pressure improved after IV fluids."),
            (14,15,"Norepinephrine was weaned off."),
            (21,22,"Urine culture growing gram negative rods.")])
    yield ("胆道感染", "疑似急性胆管炎，血培养初报革兰阴性杆菌。两次记录显示升压药需求增加。",
           profile((78,60,120,29,5.5), (48,139,35), (93,86), (38.6,39.5), (2.7,2.7),
                   (72,72), 22, (53,53), (7.23,7.21), (0.6,0.7), 2),
           [(1,2,"Suspected acute cholangitis with biliary obstruction."),
            (7,7.5,"Increasing norepinephrine requirement."),
            (15,16,"Blood cultures growing gram negative rods."),
            (20,21,"Vasopressor requirements increased again.")])
    yield ("软组织感染", "下肢蜂窝织炎，血培养提示链球菌。前期需要升压药，随后逐步减量。",
           profile((65,72,105,18,2.3), (56,126,30), (97,92), (37.6,39.2), (1.3,1.6),
                   (156,148), 18, (29,33), (7.37,7.29), (0.25,0.35), 2),
           [(2,3,"Cellulitis of the left lower leg."),
            (5,6,"Increased norepinephrine requirement."),
            (17,18,"Streptococcus detected in blood by rapid molecular testing."),
            (21,22,"Norepinephrine was tapered down as blood pressure improved.")])
    yield ("流感相关肺炎", "呼吸道检测检出甲型流感病毒，影像提示肺炎。高流量氧疗持续至评分前。",
           profile((85,72,105,29,3.6), (58,127,37), (92,81), (38.1,38.9), (1.8,1.8),
                   (112,108), 8, (45,45), (7.34,7.31), (0.65,0.8), 1),
           [(2,3,"Chest imaging suggests bilateral pneumonia."),
            (5,6,"Influenza A detected by respiratory PCR."),
            (10,11,"Oxygen requirement increased."),
            (21,22,"Still requires high-flow oxygen.")])
    yield ("缺少文本和乳酸", "仅有生命体征和部分化验。没有可用病程或乳酸值，保留结构化预测，文本校正为零。",
           profile((78,84,85,23,None), (60,120,29), (96,90), (37.4,38.4), (1.5,1.7),
                   (183,175), 13, (32,35), (7.39,7.34), (0.3,0.4), 1), [])


def generate(model, weight):
    with model.open('rb') as f:
        bundle = pickle.load(f)
    coords = list(product(*FIELDS.values()))
    assert len(coords) == 540
    output = []
    for name, summary, values, notes in cases():
        if notes:
            result = example.run(model, weight, values, notes)
            assert all(result["actual_input_text"]) and list(result["log_odds_adjustments"]) == KEYS
        else:
            frame = pd.DataFrame([values]).reindex(columns=bundle['columns'])
            base, full = frozen.score(bundle, frame)
            result = dict(values=values, notes=[], eligible=0, rule_flags_set=[],
                          actual_input_text=[""]*3, log_odds_adjustments=dict.fromkeys(KEYS, 0.),
                          component_probs=old.predict(bundle['model'], frame.to_numpy(float))[:,0].tolist(),
                          structured=float(base[0]), combined=float(full[0]))
        rows = [vary(values, v) for v in coords]
        j = coords.index(tuple(values.get(k) for k in FIELDS))
        assert rows[j] == values
        x = pd.DataFrame(rows).reindex(columns=bundle['columns']).to_numpy(float)
        grid = old.predict(bundle['model'], x).T
        assert grid.shape == (540,3) and ((0 <= grid) & (grid <= 1)).all()
        np.testing.assert_allclose(grid[j], result['component_probs'], atol=1e-12, rtol=0.)
        assert abs(float(grid[j] @ bundle['weights']) - result['structured']) < 1e-12
        record = {k:result[k] for k in ('values','notes','rule_flags_set','actual_input_text',
                                        'eligible','log_odds_adjustments','component_probs','structured','combined')}
        output.append(dict(name=name, summary=summary, **record, grid=grid.round(8).tolist()))
        print(name, j, result['eligible'], result['structured'], result['combined'], flush=True)
    assert len(output) == 6
    return dict(cases=output, fields=FIELDS)


if __name__ == '__main__':
    model, weight, destination = map(Path, sys.argv[1:])
    if destination.exists():
        raise FileExistsError(destination)
    dataset = generate(model, weight)
    with destination.open('x', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, allow_nan=False, separators=(',',':'))
