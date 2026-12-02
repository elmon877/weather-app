CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    weather_label TEXT NOT NULL,
    confidence REAL NOT NULL,
    scores JSONB NOT NULL,
    objects JSONB NOT NULL DEFAULT '[]'::jsonb,
    face_count INTEGER NOT NULL DEFAULT 0,
    faces JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_logs (
    id SERIAL PRIMARY KEY,
    user_message TEXT NOT NULL,
    assistant_reply TEXT NOT NULL,
    model_name TEXT,
    source TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
