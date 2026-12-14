package llm

import (
	"encoding/json"
	"strings"
	"testing"
)

// TestImageBlockRequestShape pins the wire format multimodal user turns
// serialize to: an OpenAI content array with the text part first, then an
// image_url part carrying the nested url.
func TestImageBlockRequestShape(t *testing.T) {
	msg := Message{Role: RoleUser, Content: []ContentBlock{
		TextBlock("what color dominates?"),
		ImageBlock("data:image/png;base64,AAECAw=="),
	}}
	b, err := json.Marshal(toOpenAIMessages("", []Message{msg}))
	if err != nil {
		t.Fatal(err)
	}
	s := string(b)
	if !strings.Contains(s, `"type":"image_url"`) {
		t.Fatalf("missing image_url part type: %s", s)
	}
	if !strings.Contains(s, `"url":"data:image/png;base64,AAECAw=="`) {
		t.Fatalf("missing nested image url: %s", s)
	}
	textIdx := strings.Index(s, `"type":"text"`)
	imgIdx := strings.Index(s, `"type":"image_url"`)
	if textIdx < 0 || imgIdx < 0 || textIdx > imgIdx {
		t.Fatalf("text part must precede image part: %s", s)
	}
	// A text-only turn must stay a plain string content (no array).
	b2, err := json.Marshal(toOpenAIMessages("", []Message{UserText("hi")}))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b2), `"content":"hi"`) {
		t.Fatalf("text-only turn regressed to array content: %s", b2)
	}
}

// TestImageBlockRoundTrip verifies a recorded image block unmarshals back to
// the canonical BlockType with its URL intact.
func TestImageBlockRoundTrip(t *testing.T) {
	wire, err := json.Marshal(ImageBlock("data:image/png;base64,AAECAw=="))
	if err != nil {
		t.Fatal(err)
	}
	var back ContentBlock
	if err := json.Unmarshal(wire, &back); err != nil {
		t.Fatal(err)
	}
	if back.Type != BlockImage {
		t.Fatalf("type = %q, want %q", back.Type, BlockImage)
	}
	if back.ImageURL != "data:image/png;base64,AAECAw==" {
		t.Fatalf("url = %q", back.ImageURL)
	}
}

// TestAnthropicRejectsImages pins the loud failure: the Anthropic provider
// must error on image blocks instead of dropping them or emitting a shape
// Anthropic would 400 on.
func TestAnthropicRejectsImages(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Model: "claude-x"}}
	_, err := p.buildBody(CompletionRequest{
		Messages:  []Message{UserImage("data:image/png;base64,AAECAw==")},
		MaxTokens: 10,
	}, false)
	if err == nil || !strings.Contains(err.Error(), "image") {
		t.Fatalf("want loud image error, got %v", err)
	}
}