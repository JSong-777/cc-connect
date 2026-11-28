package antigravity

// Local live checks for the agy-local patch (2026-11-25): model list from the
// agy CLI, reasoning effort, real context window from ACP usage_update, tier
// for /usage, native /compact, and agy's own permission modes.
//
// Opt-in: uses a signed-in agy and consumes a little inference quota.
//   CC_AGY_LIVE_LOCAL=<path to agy.exe>  CC_AGY_LIVE_PROXY=http://127.0.0.1:1083

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/chenhg5/cc-connect/core"
)

func agyLocalLiveAgent(t *testing.T, mode string) *Agent {
	binary := os.Getenv("CC_AGY_LIVE_LOCAL")
	if binary == "" {
		t.Skip("set CC_AGY_LIVE_LOCAL to the agy binary to run")
	}
	var env []string
	if p := os.Getenv("CC_AGY_LIVE_PROXY"); p != "" {
		env = append(env, "HTTPS_PROXY="+p, "HTTP_PROXY="+p, "NO_PROXY=localhost,127.0.0.1,::1")
	}
	return &Agent{cmd: binary, workDir: t.TempDir(), model: "gemini-3.8-flash-low", effort: "low", mode: mode,
		activeIdx: -1, configEnv: env, timeout: 3 * time.Minute}
}

// agyLocalTurn sends one prompt and waits for the turn result; returns the reply text.
func agyLocalTurn(t *testing.T, s core.AgentSession, prompt string) string {
	t.Helper()
	if err := s.Send(prompt, "", nil, nil); err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	deadline := time.After(150 * time.Second)
	for {
		select {
		case ev := <-s.Events():
			switch ev.Type {
			case core.EventError:
				t.Fatalf("turn %q failed: %v", prompt, ev.Error)
			case core.EventText:
				text.WriteString(ev.Content)
			case core.EventPermissionRequest:
				t.Fatalf("unexpected permission request for %s", ev.ToolName)
			case core.EventResult:
				if ev.Done {
					return text.String()
				}
			}
		case <-deadline:
			t.Fatalf("turn %q timed out", prompt)
		}
	}
}

func TestAgyLocalLive_ModelsEffortContextUsage(t *testing.T) {
	a := agyLocalLiveAgent(t, "default")

	models := a.AvailableModels(context.Background())
	names := map[string]bool{}
	for _, m := range models {
		names[m.Name] = true
	}
	if len(models) < 10 || !names["gemini-3.8-flash-low"] {
		t.Fatalf("model list from agy CLI too short or missing flash: %d %v", len(models), models)
	}
	t.Logf("models from agy CLI: %d (e.g. %s = %q)", len(models), models[0].Name, models[0].Desc)
	if again := a.AvailableModels(context.Background()); len(again) != len(models) {
		t.Fatalf("cached model list differs: %d vs %d", len(again), len(models))
	}
	if got := strings.Join(a.AvailableReasoningEfforts(), ","); got != "low,medium,high,xhigh" {
		t.Fatalf("efforts = %s", got)
	}

	s, err := a.StartSession(context.Background(), "")
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := s.(*agyACPSession); !ok {
		t.Fatal("native ACP was not selected")
	}
	reply := agyLocalTurn(t, s, "Reply with exactly the word PONG and nothing else.")
	if !strings.Contains(reply, "PONG") {
		t.Fatalf("reply = %q", reply)
	}
	cu := s.(core.ContextUsageReporter).GetContextUsage()
	if cu == nil || cu.UsedTokens <= 0 || cu.ContextWindow <= 0 {
		t.Fatalf("context usage missing: %+v", cu)
	}
	t.Logf("context: used=%d window=%d (agent-reported window=%d)", cu.UsedTokens, cu.ContextWindow, s.(*agyACPSession).agentWindow)
	if s.(*agyACPSession).agentWindow <= 0 {
		t.Fatal("agy usage_update window was not captured")
	}
	report, err := a.GetUsage(context.Background())
	if err != nil || report.Plan == "" || strings.HasPrefix(report.Plan, "tier unknown") {
		t.Fatalf("usage report: %+v %v", report, err)
	}
	t.Logf("/usage plan: %s", report.Plan)

	// Native /compact through the prompt channel.
	_ = agyLocalTurn(t, s, a.CompressCommand())
	t.Log("/compact turn completed")
	sid := s.CurrentSessionID()
	_ = s.Close()

	// Effort switch takes effect on resume (engine restarts the session after /reasoning).
	a.SetReasoningEffort("medium")
	s2, err := a.StartSession(context.Background(), sid)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = s2.Close() }()
	if s2.(*agyACPSession).effort != "medium" {
		t.Fatalf("effort not applied: %q", s2.(*agyACPSession).effort)
	}
	reply = agyLocalTurn(t, s2, "Reply with exactly the word PING2 and nothing else.")
	if !strings.Contains(reply, "PING2") {
		t.Fatalf("resumed reply = %q", reply)
	}
	t.Log("resume with effort=medium PASS")
}

func TestAgyLocalLive_AgyModes(t *testing.T) {
	for _, mode := range []string{"accept-edits", "agy-auto"} {
		a := agyLocalLiveAgent(t, normalizeMode(mode))
		s, err := a.StartSession(context.Background(), "")
		if err != nil {
			t.Fatalf("mode %s: %v", mode, err)
		}
		_ = s.Close()
		t.Logf("mode %s accepted by agy ACP (session/set_mode)", mode)
	}
}

// agy-local 2026-11-26: agy streams its reasoning as agent_thought_chunk over ACP
// (no setting needed; trivial prompts may produce none); it must reach the engine
// as EventThinking (before this it was silently dropped).
func TestAgyLocalLive_ThinkingEvents(t *testing.T) {
	a := agyLocalLiveAgent(t, "default")
	a.effort = "high"
	if m := os.Getenv("CC_AGY_LIVE_MODEL"); m != "" {
		a.model = m
	}
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()
	s, err := a.StartSession(ctx, "")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err := s.Send("Count the primes below 300 whose digits sum to 10. Reason carefully, then reply with only the number.", "", nil, nil); err != nil {
		t.Fatal(err)
	}
	var thinking, text strings.Builder
	deadline := time.After(150 * time.Second)
	for {
		select {
		case ev := <-s.Events():
			switch ev.Type {
			case core.EventError:
				t.Fatalf("turn failed: %v", ev.Error)
			case core.EventThinking:
				thinking.WriteString(ev.Content)
			case core.EventText:
				text.WriteString(ev.Content)
			case core.EventResult:
				if ev.Done {
					t.Logf("thinking %d chars: %.200q", thinking.Len(), thinking.String())
					t.Logf("reply: %q", text.String())
					if thinking.Len() == 0 {
						t.Fatal("no EventThinking received")
					}
					if strings.Contains(text.String(), thinking.String()) {
						t.Fatal("thinking leaked into reply text")
					}
					return
				}
			}
		case <-deadline:
			t.Fatal("timed out")
		}
	}
}

// agy-local 2026-11-26: after a multi-step turn the footer's context must be agy's own usage_update figure,
// not the turn's summed prompt tokens (which exceeded the window and showed ctx 100%).
func TestAgyLocalLive_ContextAfterToolTurn(t *testing.T) {
	a := agyLocalLiveAgent(t, "yolo")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	s, err := a.StartSession(ctx, "")
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	_ = agyLocalTurn(t, s, "Run these three shell commands one at a time, each as its own tool call: `echo one`, `echo two`, `echo three`. Then reply with the single word: done")
	as := s.(*agyACPSession)
	cu := as.GetContextUsage()
	if cu == nil {
		t.Fatal("no context usage")
	}
	t.Logf("used=%d window=%d turn input=%d cached=%d agentUsed=%d", cu.UsedTokens, cu.ContextWindow, cu.InputTokens, cu.CachedInputTokens, as.agentUsed)
	if as.agentUsed == 0 || cu.UsedTokens != as.agentUsed {
		t.Fatalf("context should be agy's usage_update figure %d, got %d", as.agentUsed, cu.UsedTokens)
	}
}
