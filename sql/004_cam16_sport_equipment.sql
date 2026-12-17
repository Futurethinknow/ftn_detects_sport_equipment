BEGIN;

ALTER TABLE detections.sport_equipment_items
    ADD COLUMN IF NOT EXISTS qwen_optical_type text,
    ADD COLUMN IF NOT EXISTS qwen_material_tint text,
    ADD COLUMN IF NOT EXISTS qwen_background_visible_through text,
    ADD COLUMN IF NOT EXISTS qwen_optical_type_confidence double precision,
    ADD COLUMN IF NOT EXISTS qwen_material_tint_confidence double precision,
    ADD COLUMN IF NOT EXISTS qwen_background_visible_through_confidence double precision,
    ADD COLUMN IF NOT EXISTS color_reference_s3_key text;

ALTER TABLE detections.sport_equipment_colors
    ADD COLUMN IF NOT EXISTS final_extracted_rgb text,
    ADD COLUMN IF NOT EXISTS final_extracted_jch text,
    ADD COLUMN IF NOT EXISTS ftn_cluster_id integer,
    ADD COLUMN IF NOT EXISTS pantone_id integer,
    ADD COLUMN IF NOT EXISTS archroma_id integer,
    ADD COLUMN IF NOT EXISTS csi_id integer,
    ADD COLUMN IF NOT EXISTS coloro_id integer,
    ADD COLUMN IF NOT EXISTS identity_hex text,
    ADD COLUMN IF NOT EXISTS cam16_jch double precision[],
    ADD COLUMN IF NOT EXISTS jab_cam16_ucs double precision[],
    ADD COLUMN IF NOT EXISTS lizzy_color_id text,
    ADD COLUMN IF NOT EXISTS lizzy_cam16_ucs_distance double precision,
    ADD COLUMN IF NOT EXISTS ftn_cluster_cam16_ucs_distance double precision,
    ADD COLUMN IF NOT EXISTS pantone_swatch_id integer,
    ADD COLUMN IF NOT EXISTS archroma_swatch_id integer,
    ADD COLUMN IF NOT EXISTS csi_swatch_id integer,
    ADD COLUMN IF NOT EXISTS coloro_swatch_id integer,
    ADD COLUMN IF NOT EXISTS color_matching_version text,
    ADD COLUMN IF NOT EXISTS color_reference_fingerprint text;
CREATE INDEX IF NOT EXISTS sport_equipment_colors_lizzy_color_id_idx ON detections.sport_equipment_colors (lizzy_color_id);

GRANT USAGE ON SCHEMA color TO ftn_detections;
GRANT SELECT ON color.colors, color.clusters, color.cluster_sets, color.system_mappings,
    color.systems, color.color_labels, color.swatches TO ftn_detections;

COMMIT;
