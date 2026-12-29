from __future__ import annotations

from typing import Any
from ..config import load_registry_mapping
from ..types import MeasurementResult, VisitData


def _derive_helper_fields(visit: VisitData, by_id: dict[str, MeasurementResult]) -> dict[str, Any]:
    """Вспомогательные поля, ожидаемые маппингом pathways-shoulder v1.1."""
    ref_s = visit.series.get(visit.ref_series_id or "") if visit.ref_series_id else None
    if ref_s is None and visit.series:
        ref_s = next(iter(visit.series.values()))

    seqs_summary = ", ".join(sorted({f"{s.seq_tag} {s.plane_tag}" for s in visit.series.values()}))
    primary_st = round(float(ref_s.slice_thickness_mm), 2) if ref_s else None

    # Флаг атрофии мышц по Zanetti / Thomazeau
    atrophy_muscles: list[str] = []
    r_tan = by_id.get("tangent_sign_zanetti")
    r_or = by_id.get("thomazeau_occupation_ratio")
    if (r_tan and r_tan.qc != "FAIL" and r_tan.value == "positive") or (
        r_or and r_or.qc != "FAIL" and r_or.value is not None and float(r_or.value) < 0.60
    ):
        atrophy_muscles.append("надостная мышца")

    if atrophy_muscles:
        atrophy_flag: bool | None = True
        atrophy_list_ru: str | None = ", ".join(atrophy_muscles)
    elif (r_tan and r_tan.qc != "FAIL") or (r_or and r_or.qc != "FAIL"):
        atrophy_flag = False
        atrophy_list_ru = None
    else:
        atrophy_flag = None
        atrophy_list_ru = None

    # Положение головки плечевой кости по Walch GHSI и кранио-каудальной миграции
    r_ghsi = by_id.get("subluxation_walch_ghsi_pct")
    r_si = by_id.get("humeral_head_migration_si_mm")
    head_pos: str | None = None
    head_pos_details: str | None = None
    if r_ghsi and r_ghsi.qc != "FAIL" and r_ghsi.value is not None:
        gv = float(r_ghsi.value)
        parts = []
        if gv > 55.0:
            head_pos = "задний подвывих"
            parts.append(f"Walch GHSI={gv:.1f}% (>55%)")
        elif gv < 45.0:
            head_pos = "передний подвывих"
            parts.append(f"Walch GHSI={gv:.1f}% (<45%)")
        else:
            head_pos = "центрирована"
            parts.append(f"Walch GHSI={gv:.1f}%")
        if r_si and r_si.qc != "FAIL" and r_si.value is not None:
            sv = float(r_si.value)
            if sv > 3.0:
                parts.append(f"миграция вверх +{sv:.1f} мм")
            elif sv < -3.0:
                parts.append(f"миграция вниз {sv:.1f} мм")
        head_pos_details = "; ".join(parts)

    return {
        "meta.primary_slice_thickness_mm": primary_st,
        "meta.sequences_summary": seqs_summary,
        "muscle_atrophy_flag": atrophy_flag,
        "muscle_atrophy_list_ru": atrophy_list_ru,
        "humeral_head_position": head_pos,
        "humeral_head_position_details_ru": head_pos_details,
    }


def build_registry_export(
    visit: VisitData,
    results: list[MeasurementResult],
    mapping_path: str | None = None,
) -> dict[str, Any]:
    """Сформировать структуру экспорта для регистра Pathways Shoulder (v1.1)."""
    mapping = load_registry_mapping(mapping_path)
    by_id: dict[str, MeasurementResult] = {r.param_id: r for r in results}
    helpers = _derive_helper_fields(visit, by_id)

    def _resolve(src_key: str) -> tuple[Any, str | None]:
        if src_key in helpers:
            return helpers[src_key], "DERIVED"
        r = by_id.get(src_key)
        if r is None:
            return None, "NOT_IMPLEMENTED_IN_V1"
        if r.qc == "FAIL":
            return None, "FAIL"
        return r.value, r.qc

    direct_out: dict[str, Any] = {}
    extended_out: dict[str, Any] = {}
    field_qc: dict[str, str | None] = {}

    for target_field, src_key in (mapping.get("direct_prefill") or {}).items():
        val, qc = _resolve(str(src_key))
        direct_out[target_field] = val
        field_qc[target_field] = qc

    for target_field, src_key in (mapping.get("extended_v1_0_prefill") or {}).items():
        val, qc = _resolve(str(src_key))
        extended_out[target_field] = val
        field_qc[target_field] = qc

    # Дополнительные P0-поля MRI-metry, полезные для регистра
    extra_p0_fields = [
        "humeral_head_diameter_mm",
        "humeral_head_radius_mm",
        "glenoid_version_friedman_2d_deg",
        "glenoid_version_3d_deg",
        "glenoid_beta_maurer_deg",
        "glenoid_inclination_maurer_deg",
        "subluxation_walch_ghsi_pct",
        "subluxation_shsi_pct",
        "ahd_3d_mm",
        "acromial_slope_deg",
        "acromial_concavity_depth_mm",
        "acromial_curvature_1_per_m",
        "acromial_anterior_hook_angle_deg",
        "laa_deg",
        "csa_3d_proj_deg",
        "gfdi_3muscle",
        "gfdi_continuous_pct",
        "glenoid_height_mm_jin2026",
        "glenoid_width_mm_jin2026",
        "glenoid_index_jin2026",
        "glenoid_version_jin2026_deg",
        "glenoid_inclination_jin2026_deg",
        "glenoid_depth_mm_jin2026",
        "humeral_head_containment_angle_jin2026_deg",
        "glenoid_inferior_circle_diameter_mm_jin2026",
        "head_to_glenoid_diameter_ratio_jin2026",
    ]
    extra_p0_out: dict[str, Any] = {}
    for k in extra_p0_fields:
        val, qc = _resolve(k)
        extra_p0_out[k] = val
        field_qc[k] = qc

    return {
        "target_app": mapping.get("target_app", "pathways-shoulder"),
        "protocol_version": mapping.get("protocol_version", "v1.1"),
        "modality": mapping.get("modality", "МРТ"),
        "visit_id": visit.visit_id,
        "side": visit.side,
        "tendon_tears_deferred": True,
        "direct_prefill": direct_out,
        "extended_v1_0_prefill": extended_out,
        "additional_p0_morphometry": extra_p0_out,
        "field_qc": field_qc,
    }
