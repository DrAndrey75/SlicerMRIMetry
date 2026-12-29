from __future__ import annotations

from typing import Any
from ..types import MeasurementResult, VisitData


def _fmt_qc_prefix(r: MeasurementResult) -> str:
    if r.qc == "WARN":
        reasons = ", ".join(r.flags) if r.flags else "ограничение качества"
        return f"Ориентировочно (ограничение: {reasons}): "
    return ""


def _src(r: MeasurementResult) -> str:
    return f" [{', '.join(r.series)}]" if r.series else ""


def generate_draft_report_ru(
    visit: VisitData,
    results: list[MeasurementResult],
) -> str:
    """Детерминистический черновик морфометрического заключения строго по Разделу 9 спецификации.

    Жёсткие запреты (Раздел 9.4):
    - Никаких окончательных клинических диагнозов и показаний к хирургическому лечению;
    - Никаких утверждений об отсутствии патологии несегментируемых структур (губа, хрящ, нервы);
    - Никаких числовых выводов при QC == FAIL (только причина неоценимости);
    - Обязательные оговорки для AHD (положение лёжа) и CSA (3D-проекция на МРТ vs Grashey).
    """
    by_id: dict[str, MeasurementResult] = {r.param_id: r for r in results}
    lines: list[str] = []

    side_ru = {"R": "правого", "L": "левого"}.get(visit.side, "неуточнённой стороны")
    lines.append("[ЧЕРНОВИК — ТРЕБУЕТ ПРОВЕРКИ ВРАЧОМ]")
    lines.append(f"Автоматическая МРТ-морфометрия {side_ru} плечевого сустава (исследование: {visit.visit_id})")
    lines.append("Схема сегментации: shoulder_master_v3 (Task11, ключица M_20mm; блок разрывов сухожилий отложен в v1).")
    lines.append("")

    # Раздел 9.3: Автоматические дисклеймеры
    disclaimers: list[str] = []
    seqs = {s.seq_tag for s in visit.series.values()}
    has_non_fs_t1 = any((s.seq_tag == "T1" and not s.is_fat_suppressed_meta) for s in visit.series.values())
    if not has_non_fs_t1:
        disclaimers.append(
            "ВНИМАНИЕ: Жировая инфильтрация (Goutallier/Fuchs) не оценивалась из-за отсутствия серии T1 без жироподавления (или выполнена только ориентировочно по PD при её наличии)."
        )
    if "T2ME2D" in seqs:
        disclaimers.append(
            "ВНИМАНИЕ: Серия T2ME2D подвержена артефактам магнитной восприимчивости (blooming кортикальной кости и кальцинатов); костные размеры по ней ориентировочны."
        )
    if len(visit.series) == 1:
        disclaimers.append(
            "ВНИМАНИЕ: Исследование обработано в односерийном режиме (single_series_only); 3D-параметры и границы перпендикулярно нативной плоскости имеют ограниченный статус."
        )
    if disclaimers:
        lines.append("Предупреждения протокола:")
        for d in disclaimers:
            lines.append(f"- {d}")
        lines.append("")

    # --- Блок 1: Кости и гленогумеральный сустав ---
    lines.append("1. Костная морфометрия плечевого сустава:")

    r_hd = by_id.get("humeral_head_diameter_mm")
    r_hr = by_id.get("humeral_head_radius_mm")
    if r_hd and r_hd.qc != "FAIL" and r_hd.value is not None:
        r_str = f", радиус R = {r_hr.value:.1f} мм" if (r_hr and r_hr.value is not None) else ""
        lines.append(f"- {_fmt_qc_prefix(r_hd)}Диаметр головки плечевой кости составляет {r_hd.value:.1f} мм{r_str}{_src(r_hd)}.")
    elif r_hd:
        lines.append(f"- Диаметр головки плечевой кости не оценён (причина: {', '.join(r_hd.flags) or 'QC FAIL'}).")

    r_ver = by_id.get("glenoid_version_friedman_2d_deg")
    r_ver3 = by_id.get("glenoid_version_3d_deg")
    if r_ver and r_ver.qc != "FAIL" and r_ver.value is not None:
        v = float(r_ver.value)
        if v < -15.0:
            desc = "выраженная ретроверсия гленоида (< -15°)"
        elif v < -10.0:
            desc = "умеренная ретроверсия гленоида (< -10°)"
        elif v > 5.0:
            desc = "избыточная антеверсия гленоида (> +5°)"
        else:
            desc = "в пределах референсного диапазона"
        v3_str = f" (3D-версия: {r_ver3.value:+.1f}°)" if (r_ver3 and r_ver3.qc != "FAIL" and r_ver3.value is not None) else ""
        lines.append(f"- {_fmt_qc_prefix(r_ver)}Версия гленоида по Friedman: {v:+.1f}° — {desc}{v3_str}{_src(r_ver)}.")
    elif r_ver:
        lines.append(f"- Версия гленоида по Friedman не оценена (причина: {', '.join(r_ver.flags) or 'медиальный край лопатки вне поля обзора'}).")

    r_inc = by_id.get("glenoid_inclination_maurer_deg")
    r_beta = by_id.get("glenoid_beta_maurer_deg")
    if r_inc and r_inc.qc != "FAIL" and r_inc.value is not None:
        inc_v = float(r_inc.value)
        beta_str = f", угол β по Maurer = {r_beta.value:.1f}°" if (r_beta and r_beta.value is not None) else ""
        note = " (повышенная верхняя инклинация, > +12°)" if inc_v > 12.0 else ""
        lines.append(f"- {_fmt_qc_prefix(r_inc)}Инклинация гленоида: {inc_v:+.1f}°{beta_str}{note}{_src(r_inc)}.")
    elif r_inc:
        lines.append(f"- Инклинация гленоида по Maurer не оценена (причина: {', '.join(r_inc.flags) or 'QC FAIL'}).")

    r_ghsi = by_id.get("subluxation_walch_ghsi_pct")
    r_shsi = by_id.get("subluxation_shsi_pct")
    if r_ghsi and r_ghsi.qc != "FAIL" and r_ghsi.value is not None:
        gv = float(r_ghsi.value)
        if gv > 55.0:
            s_desc = "признаки заднего подвывиха (> 55%)"
        elif gv < 45.0:
            s_desc = "признаки переднего подвывиха (< 45%)"
        else:
            s_desc = "центрированное положение (45–55%)"
        shsi_str = f"; скапулогумеральный индекс SHSI: {r_shsi.value:.1f}%" if (r_shsi and r_shsi.qc != "FAIL" and r_shsi.value is not None) else ""
        lines.append(f"- {_fmt_qc_prefix(r_ghsi)}Индекс подвывиха Walch (GHSI): {gv:.1f}% — {s_desc}{shsi_str}{_src(r_ghsi)}.")
    elif r_ghsi:
        lines.append(f"- Подвывих головки плечевой кости не оценён (причина: {', '.join(r_ghsi.flags) or 'QC FAIL'}).")

    r_ahd2 = by_id.get("ahd_2d_cor_mm")
    r_ahd3 = by_id.get("ahd_3d_mm")
    if r_ahd2 and r_ahd2.qc != "FAIL" and r_ahd2.value is not None:
        av = float(r_ahd2.value)
        if av < 6.0:
            a_note = "выраженное сужение (< 6 мм)"
        elif av < 7.0:
            a_note = "пограничное сужение (< 7 мм)"
        else:
            a_note = "в пределах ориентировочной нормы (7–11 мм)"
        a3_str = f", AHD 3D = {r_ahd3.value:.1f} мм" if (r_ahd3 and r_ahd3.qc != "FAIL" and r_ahd3.value is not None) else ""
        lines.append(
            f"- {_fmt_qc_prefix(r_ahd2)}Акромиально-плечевое расстояние на корональной МРТ (AHD 2D): {av:.1f} мм ({a_note}; учитывать положение лёжа на МРТ){a3_str}{_src(r_ahd2)}."
        )
    elif r_ahd2:
        lines.append(f"- Акромиально-плечевое расстояние (AHD 2D Cor) не оценено (причина: {', '.join(r_ahd2.flags) or 'QC FAIL'}).")

    lines.append("")


    # 3D-параметры гленоида по Jin et al. (JSES 2026; КТ-определения на МРТ)
    r_gh = by_id.get("glenoid_height_mm_jin2026")
    r_gw = by_id.get("glenoid_width_mm_jin2026")
    r_gi = by_id.get("glenoid_index_jin2026")
    r_gd = by_id.get("glenoid_depth_mm_jin2026")
    r_ca = by_id.get("humeral_head_containment_angle_jin2026_deg")
    r_dr = by_id.get("head_to_glenoid_diameter_ratio_jin2026")
    jin_parts = []
    if r_gh and r_gh.qc != "FAIL" and r_gh.value is not None and r_gw and r_gw.value is not None:
        gi_s = f", GI = {r_gi.value:.2f}" if (r_gi and r_gi.value is not None) else ""
        jin_parts.append(f"размеры гленоида {r_gh.value:.1f} × {r_gw.value:.1f} мм{gi_s}")
    if r_gd and r_gd.qc != "FAIL" and r_gd.value is not None:
        jin_parts.append(f"глубина гленоида {r_gd.value:.1f} мм")
    if r_ca and r_ca.qc != "FAIL" and r_ca.value is not None:
        jin_parts.append(f"угол охвата головки {r_ca.value:.1f}°")
    if r_dr and r_dr.qc != "FAIL" and r_dr.value is not None:
        jin_parts.append(f"отношение диаметров D/d = {r_dr.value:.2f}")
    if jin_parts:
        lines.append(f"- Морфометрия гленоида по Jin et al. (2026, КТ-определения на МРТ): {'; '.join(jin_parts)}.")

    # --- Блок 2: Акромион ---
    lines.append("2. Морфометрия акромиона:")

    r_big = by_id.get("bigliani_type")
    r_slp = by_id.get("acromial_slope_deg")
    r_cnc = by_id.get("acromial_concavity_depth_mm")
    r_kap = by_id.get("acromial_curvature_1_per_m")
    r_hok = by_id.get("acromial_anterior_hook_angle_deg")
    if r_big and r_big.qc != "FAIL" and r_big.value is not None:
        parts_acr = []
        if r_slp and r_slp.qc != "FAIL" and r_slp.value is not None:
            parts_acr.append(f"α_slope = {r_slp.value:.1f}°")
        if r_cnc and r_cnc.qc != "FAIL" and r_cnc.value is not None:
            parts_acr.append(f"глубина вогнутости = {r_cnc.value:+.1f} мм")
        if r_kap and r_kap.qc != "FAIL" and r_kap.value is not None:
            rad = (r_kap.uncertainty or {}).get("radius_of_curvature_mm")
            rad_s = f" (R ≈ {rad:.0f} мм)" if isinstance(rad, (int, float)) else ""
            parts_acr.append(f"кривизна κ = {r_kap.value:+.1f} 1/м{rad_s}")
        if r_hok and r_hok.qc != "FAIL" and r_hok.value is not None:
            parts_acr.append(f"передний перегиб = {r_hok.value:.1f}°")
        agr = (r_big.uncertainty or {}).get("reformat_agreement")
        agr_s = f", согласие реформатов {int(round(agr * 100))}%" if isinstance(agr, (int, float)) else ""
        extra_s = (", " + ", ".join(parts_acr)) if parts_acr else ""
        lines.append(f"- {_fmt_qc_prefix(r_big)}Морфологический тип акромиона по Bigliani: тип {r_big.value}{agr_s}{extra_s}{_src(r_big)}.")
    elif r_big:
        lines.append(f"- Тип акромиона по Bigliani не оценён (причина: {', '.join(r_big.flags) or 'QC FAIL'}).")

    r_laa = by_id.get("laa_deg")
    if r_laa and r_laa.qc != "FAIL" and r_laa.value is not None:
        lv = float(r_laa.value)
        l_note = "сниженный (≤ 70°)" if lv <= 70.0 else "в пределах референсного диапазона (> 70°)"
        lines.append(f"- {_fmt_qc_prefix(r_laa)}Латеральный акромиальный угол (LAA): {lv:.1f}° — {l_note}{_src(r_laa)}.")
    elif r_laa:
        lines.append(f"- Латеральный акромиальный угол (LAA) не оценён (причина: {', '.join(r_laa.flags) or 'QC FAIL'}).")

    r_csa = by_id.get("csa_3d_proj_deg")
    if r_csa and r_csa.qc != "FAIL" and r_csa.value is not None:
        cv = float(r_csa.value)
        if cv > 35.0:
            c_note = "увеличенный (> 35°)"
        elif cv < 30.0:
            c_note = "сниженный (< 30°)"
        else:
            c_note = "в пределах нормы (30–35°)"
        lines.append(
            f"- {_fmt_qc_prefix(r_csa)}Критический плечевой угол (CSA, 3D-проекция на плоскость лопатки): {cv:.1f}° — {c_note} (учитывать отличия МРТ от рентгенографии Grashey){_src(r_csa)}."
        )
    elif r_csa:
        lines.append(f"- Критический плечевой угол (CSA) не оценён (причина: {', '.join(r_csa.flags) or 'QC FAIL'}).")

    lines.append("")

    # --- Блок 3: Мышцы ротаторной манжеты ---
    lines.append("3. Мышцы ротаторной манжеты (Y-срез, объёмы и жировая инфильтрация):")

    r_tan = by_id.get("tangent_sign_zanetti")
    r_dt = by_id.get("tangent_sign_d_tan_mm")
    if r_tan and r_tan.qc != "FAIL" and r_tan.value is not None:
        t_ru = {"positive": "положительный", "borderline": "пограничный", "negative": "отрицательный"}.get(str(r_tan.value), str(r_tan.value))
        dt_str = f" (d_tan = {r_dt.value:+.1f} мм)" if (r_dt and r_dt.value is not None) else ""
        lines.append(f"- {_fmt_qc_prefix(r_tan)}Симптом касательной Zanetti: {t_ru}{dt_str}{_src(r_tan)}.")
    elif r_tan:
        lines.append(f"- Симптом касательной Zanetti не оценён (причина: {', '.join(r_tan.flags) or 'Y-срез не найден'}).")

    r_or = by_id.get("thomazeau_occupation_ratio")
    r_og = by_id.get("thomazeau_grade")
    if r_or and r_or.qc != "FAIL" and r_or.value is not None:
        grade_map = {1: "стадия 1 (норма / лёгкая атрофия)", 2: "стадия 2 (умеренная атрофия)", 3: "стадия 3 (выраженная атрофия)"}
        g_str = grade_map.get(int(r_og.value), "") if (r_og and r_og.value is not None) else ""
        lines.append(f"- {_fmt_qc_prefix(r_or)}Коэффициент заполнения надостной ямки Thomazeau (OR): {r_or.value:.2f} — {g_str}{_src(r_or)}.")
    elif r_or:
        lines.append(f"- Коэффициент заполнения надостной ямки Thomazeau не оценён (причина: {', '.join(r_or.flags) or 'Y-срез не найден'}).")

    # Goutallier / GFDI
    g_parts = []
    for key, label_ru in [("ssp", "SSP"), ("isp", "ISP"), ("ssc", "SSC"), ("tm", "TM")]:
        rg = by_id.get(f"goutallier_proxy_{key}")
        rf = by_id.get(f"goutallier_fsi_{key}_pct")
        if rg and rg.qc != "FAIL" and rg.value is not None:
            fsi_s = f", FSI={rf.value:.0f}%" if (rf and rf.value is not None) else ""
            g_parts.append(f"{label_ru}: стадия {rg.value}{fsi_s}")
    if g_parts:
        r_g0 = by_id.get("goutallier_proxy_ssp")
        pref = _fmt_qc_prefix(r_g0) if r_g0 else ""
        src_g = _src(r_g0) if r_g0 else ""
        lines.append(f"- {pref}Жировая инфильтрация (T1-прокси Fuchs/Goutallier): {'; '.join(g_parts)}{src_g}.")
        r_gfdi = by_id.get("gfdi_3muscle")
        if r_gfdi and r_gfdi.qc != "FAIL" and r_gfdi.value is not None:
            lines.append(f"- {_fmt_qc_prefix(r_gfdi)}Глобальный индекс жировой дегенерации (GFDI, 3 мышцы): {r_gfdi.value:.2f}{_src(r_gfdi)}.")
    else:
        r_g0 = by_id.get("goutallier_proxy_ssp")
        reason = ", ".join(r_g0.flags) if (r_g0 and r_g0.flags) else "отсутствует серия T1 без жироподавления"
        lines.append(f"- Жировая инфильтрация (Goutallier/Fuchs и GFDI) не оценена (причина: {reason}).")

    lines.append("")
    lines.append(
        "Примечание: Данный документ является автоматическим морфометрическим черновиком и не содержит клинического диагноза, оценки несегментируемых структур (суставной губы, хряща, сосудисто-нервных образований) или рекомендаций по лечению. Требуется клинико-рентгенологическое сопоставление врачом."
    )
    return "\n".join(lines) + "\n"
