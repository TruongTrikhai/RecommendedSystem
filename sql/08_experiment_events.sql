-- Canonical inputs after delivery retries have been reconciled.
-- The demo creates all five tables in an empty, in-memory DuckDB connection.
CREATE TEMP TABLE homepage_entries (
    experiment_id VARCHAR,
    customer_key VARCHAR,
    opened_at TIMESTAMPTZ NOT NULL,
    last_paid_at TIMESTAMPTZ,
    PRIMARY KEY (experiment_id, customer_key),
    CHECK (last_paid_at < opened_at)
);

CREATE TEMP TABLE assignments (
    experiment_id VARCHAR,
    customer_key VARCHAR,
    assigned_at TIMESTAMPTZ NOT NULL,
    arm VARCHAR NOT NULL,
    policy_version VARCHAR NOT NULL,
    first_request_id VARCHAR NOT NULL,
    PRIMARY KEY (experiment_id, customer_key),
    FOREIGN KEY (experiment_id, customer_key) REFERENCES homepage_entries,
    UNIQUE (experiment_id, first_request_id),
    CHECK ((arm = 'A' AND policy_version = 'B0-v1')
        OR (arm = 'B' AND policy_version = 'R2-v1'))
);

-- One terminal outcome per request, including failures. A loaded list can stay off screen.
CREATE TEMP TABLE deliveries (
    experiment_id VARCHAR,
    request_id VARCHAR,
    customer_key VARCHAR NOT NULL,
    policy_version VARCHAR NOT NULL,
    requested_at TIMESTAMPTZ NOT NULL,
    status VARCHAR NOT NULL,
    latency_ms INTEGER NOT NULL,
    visible_at TIMESTAMPTZ,
    PRIMARY KEY (experiment_id, request_id),
    FOREIGN KEY (experiment_id, customer_key) REFERENCES assignments,
    CHECK (status IN ('loaded', 'error', 'timeout')),
    CHECK (latency_ms >= 0),
    CHECK (visible_at IS NULL OR (status = 'loaded'
        AND visible_at >= requested_at + latency_ms * INTERVAL '1 millisecond'))
);

CREATE TEMP TABLE list_clicks (
    experiment_id VARCHAR,
    click_id VARCHAR,
    request_id VARCHAR NOT NULL,
    clicked_at TIMESTAMPTZ NOT NULL,
    slot INTEGER NOT NULL CHECK (slot BETWEEN 1 AND 12),
    PRIMARY KEY (experiment_id, click_id),
    FOREIGN KEY (experiment_id, request_id) REFERENCES deliveries
);

-- The independent order feed has no experiment, impression or click requirement.
CREATE TEMP TABLE paid_orders (
    order_key VARCHAR PRIMARY KEY,
    customer_key VARCHAR NOT NULL,
    paid_at TIMESTAMPTZ NOT NULL
);
