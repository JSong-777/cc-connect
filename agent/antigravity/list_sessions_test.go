package antigravity

import (
	"database/sql"
	"os"
	"path/filepath"
	"testing"
)

func TestListAntigravityCLISessions(t *testing.T) {
	homeDir := t.TempDir()
	cliDir := filepath.Join(homeDir, ".gemini", "antigravity-cli")
	if err := os.MkdirAll(cliDir, 0o755); err != nil {
		t.Fatal(err)
	}
	dbPath := filepath.Join(cliDir, "conversation_summaries.db")
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	_, err = db.Exec(`
		CREATE TABLE conversation_summaries (
			conversation_id text PRIMARY KEY,
			title text NOT NULL DEFAULT "",
			preview text NOT NULL DEFAULT "",
			step_count integer NOT NULL DEFAULT 0,
			last_modified_time datetime NOT NULL,
			workspace_uris text NOT NULL,
			parent_conversation_id text NOT NULL DEFAULT "",
			killed numeric NOT NULL DEFAULT false
		);
		INSERT INTO conversation_summaries VALUES
			('id-1', 'First Task', 'preview 1', 12, '2026-12-03 10:00:00.123+00:00', '["file:///E:/ai_workspace/agy_workspace_agnes"]', '', 0),
			('id-2', '', 'Second line' || char(10) || 'ignored', 4, '2026-12-03 11:00:00+00:00', '["file:///E:/ai_workspace/agy_workspace_agnes"]', '', 0),
			('id-sub', 'Subagent', 'sub', 2, '2026-12-03 12:00:00+00:00', '["file:///E:/ai_workspace/agy_workspace_agnes"]', 'id-1', 0),
			('id-killed', 'Killed', 'killed', 2, '2026-12-03 12:00:00+00:00', '["file:///E:/ai_workspace/agy_workspace_agnes"]', '', 1),
			('id-other', 'Other WS', 'other', 8, '2026-12-03 12:00:00+00:00', '["file:///E:/ai_workspace/other"]', '', 0);
	`)
	if err != nil {
		t.Fatal(err)
	}

	sessions, found, err := listAntigravityCLISessions(homeDir, `E:\ai_workspace\agy_workspace_agnes`)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !found {
		t.Fatal("expected foundDB=true")
	}
	if len(sessions) != 2 {
		t.Fatalf("expected 2 sessions, got %d: %+v", len(sessions), sessions)
	}
	if sessions[0].ID != "id-2" || sessions[0].Summary != "Second line" || sessions[0].MessageCount != 4 {
		t.Fatalf("unexpected first session: %+v", sessions[0])
	}
	if sessions[1].ID != "id-1" || sessions[1].Summary != "First Task" || sessions[1].MessageCount != 12 {
		t.Fatalf("unexpected second session: %+v", sessions[1])
	}
}
