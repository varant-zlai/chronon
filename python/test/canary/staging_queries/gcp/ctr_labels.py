from joins.gcp import demo

from ai.chronon.types import EngineType, StagingQuery, TableDependency

# For modular join backfills
v1 = StagingQuery(
    query=f"""
SELECT 
    *,
    case when rand() < 0.5 then 0 else 1 end as label
FROM {demo.derivations_v1.table}__derived
WHERE ds BETWEEN {{{{ start_date }}}} AND {{{{ end_date }}}}
""",
    output_namespace="data",
    dependencies=[
        TableDependency(table=f"{demo.derivations_v1.table}__derived", partition_column="ds", start_offset=0, end_offset=0),
    ],
    version=1,
)


v2 = StagingQuery(
    query=f"""
SELECT
    *,
    CASE
        WHEN event_type = 'click' THEN 1
        ELSE 0
    END AS label
FROM {demo.derivations_v2.table}__derived
WHERE ds BETWEEN {{{{ start_date }}}} AND {{{{ end_date }}}}
  AND event_type IN ('view', 'click')
""",
    output_namespace="data",
    engine_type=EngineType.BIGQUERY,
    dependencies=[
        TableDependency(table=f"{demo.derivations_v2.table}__derived", partition_column="ds", start_offset=0, end_offset=0),
    ],
    version=2,
)
