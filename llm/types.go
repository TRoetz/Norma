// Package llm defines a vendor-neutral message model and a pluggable Provider
// interface, with adapters that speak the Anthropic Messages API and the OpenAI
// Chat Completions API. The internal model mirrors Anthropic's content-block
// shape (the richer superset, including thinking and structured tool results);
// the OpenAI adapter translates at its boundary. This lets the harness be
// written once against a single representation while remaining compatible with
// any model reachable through either wire format.
package llm

import "encoding/json"

// Role identifies the author of a message.
type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

// BlockType enumerates the kinds of content a message block may carry.
type BlockType string

const (
	BlockText       BlockType = "text"
	BlockThinking   BlockType = "thinking"
	BlockToolUse    BlockType = "tool_use"
	BlockToolResult BlockType = "tool_result"
	// BlockRedactedThinking is Anthropic's encrypted thinking block. Its opaque
	// Data must be replayed verbatim, like a thinking block's signature.
	BlockRedactedThinking BlockType = "redacted_thinking"
	// BlockImage carries an image (base64 data URI or http(s) URL) for
	// multimodal requests. It marshals as the OpenAI image_url part shape;
	// only OpenAI-compatible providers serialize it (the Anthropic provider
	// rejects image blocks loudly rather than dropping them).
	BlockImage BlockType = "image"
)

// ContentBlock is one piece of message content. Which fields are populated
// depends on Type. This is the Anthropic content-block union.
type ContentBlock struct {
	Type BlockType `json:"type"`

	// Text block.
	Text string `json:"text,omitempty"`

	// Thinking block (extended thinking). Anthropic requires the field to be
	// named "thinking" (not "text") and requires "signature" when replaying
	// the block in multi-turn history. The field is required even when empty
	// (display-omitted thinking), so MarshalJSON always emits it for this type.
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`

	// RedactedThinking block: the encrypted payload, replayed unchanged.
	Data string `json:"data,omitempty"`

	// Image block (see BlockImage): a data: URI or http(s) URL. Kept out of
	// the default marshal (json:"-") because the wire shape is nested
	// ("image_url":{"url":...}); MarshalJSON/UnmarshalJSON handle it.
	ImageURL string `json:"-"`

	// ToolUse: a model request to invoke a tool.
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`

	// ThoughtSignature is Gemini's opaque per-tool-call token, present on a
	// tool_use block only when the model was reached through Gemini's
	// OpenAI-compatible endpoint (generativelanguage.googleapis.com/.../openai).
	// A Gemini thinking model requires this value to be echoed back verbatim on
	// the same tool call when the turn is replayed in multi-turn history;
	// otherwise the API rejects the request with "Function call is missing a
	// thought_signature in functionCall parts."
	// See https://ai.google.dev/gemini-api/docs/thinking#signatures.
	//
	// It is provider-scoped state that outlives the provider that issued it:
	// transcripts persist llm.Message verbatim, so a session recorded against
	// Gemini can be resumed, summarized or sub-agented with a DIFFERENT provider
	// configured. Two consequences, handled in opposite ways:
	//
	//   - Anthropic: ContentBlock is marshaled straight into anthropicReq, so a
	//     populated field would become an unknown key inside a tool_use block
	//     and draw "Extra inputs are not permitted". filterThinkingBlocks
	//     clears it on the way out; this field must never reach that wire.
	//   - Other OpenAI-compatible gateways: toOpenAIMessages replays it
	//     unconditionally, because the alternative — sniffing the base URL for
	//     Google's host — silently drops the signature for anyone reaching
	//     Gemini through a proxy or Vertex-style path, re-breaking the exact
	//     rejection this field exists to prevent. Over-sending costs a 400 only
	//     on a gateway that both forbids unknown fields AND is being fed a
	//     history recorded elsewhere; that fails loudly and is recoverable,
	//     whereas a dropped signature fails on every Gemini turn.
	ThoughtSignature string `json:"thought_signature,omitempty"`

	// ToolResult: the outcome of a tool, fed back to the model.
	ToolUseID string         `json:"tool_use_id,omitempty"`
	Content   []ContentBlock `json:"content,omitempty"`
	IsError   bool           `json:"is_error,omitempty"`
}

// MarshalJSON keeps the "thinking" key on thinking blocks even when it is
// empty: Anthropic returns {"thinking":"","signature":...} when thinking
// display is omitted, and replaying it without the key is rejected with
// "missing field thinking". A thinking block is written in exactly the shape
// Anthropic sends it; every other block marshals as before.
func (b ContentBlock) MarshalJSON() ([]byte, error) {
	if b.Type == BlockThinking {
		return json.Marshal(struct {
			Type      BlockType `json:"type"`
			Thinking  string    `json:"thinking"`
			Signature string    `json:"signature,omitempty"`
		}{b.Type, b.Thinking, b.Signature})
	}
	if b.Type == BlockImage {
		// OpenAI-compatible endpoints expect the part type literal
		// "image_url" (the canonical BlockType is "image"); the nested
		// url payload is what the proxy actually decodes.
		return json.Marshal(struct {
			Type     string    `json:"type"`
			ImageURL wireImage `json:"image_url"`
		}{"image_url", wireImage{URL: b.ImageURL}})
	}
	type plain ContentBlock
	return json.Marshal(plain(b))
}

// wireImage is the OpenAI image_url payload: {"url": "..."}.
type wireImage struct {
	URL string `json:"url"`
}

// UnmarshalJSON mirrors MarshalJSON: the wire type for image blocks is
// "image_url" (not the canonical "image"), with a nested url.
func (b *ContentBlock) UnmarshalJSON(data []byte) error {
	type plain ContentBlock
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	if p.Type == "image_url" {
		var w struct {
			ImageURL wireImage `json:"image_url"`
		}
		if err := json.Unmarshal(data, &w); err != nil {
			return err
		}
		p.Type = BlockImage
		p.ImageURL = w.ImageURL.URL
	}
	*b = ContentBlock(p)
	return nil
}

// ImageBlock builds an image content block from a data URI or URL.
func ImageBlock(url string) ContentBlock {
	return ContentBlock{Type: BlockImage, ImageURL: url}
}

// TextBlock builds a text content block.
func TextBlock(s string) ContentBlock { return ContentBlock{Type: BlockText, Text: s} }

// ToolResultText builds a tool_result block carrying a single text block.
func ToolResultText(toolUseID, text string, isError bool) ContentBlock {
	return ContentBlock{
		Type:      BlockToolResult,
		ToolUseID: toolUseID,
		Content:   []ContentBlock{TextBlock(text)},
		IsError:   isError,
	}
}

// Message is a single conversation turn.
type Message struct {
	Role    Role           `json:"role"`
	Content []ContentBlock `json:"content"`
}

// UserText builds a user message with one text block.
func UserText(s string) Message {
	return Message{Role: RoleUser, Content: []ContentBlock{TextBlock(s)}}
}

// UserImage builds a user message carrying one image block only.
func UserImage(url string) Message {
	return Message{Role: RoleUser, Content: []ContentBlock{ImageBlock(url)}}
}

// ToolUses returns the tool_use blocks of a message.
func (m Message) ToolUses() []ContentBlock {
	var out []ContentBlock
	for _, b := range m.Content {
		if b.Type == BlockToolUse {
			out = append(out, b)
		}
	}
	return out
}

// Text concatenates all text blocks of a message.
func (m Message) Text() string {
	var s string
	for _, b := range m.Content {
		if b.Type == BlockText {
			s += b.Text
		}
	}
	return s
}

// Usage reports token accounting, including prompt-cache tokens (FR-03.8).
type Usage struct {
	InputTokens      int `json:"input_tokens"`
	OutputTokens     int `json:"output_tokens"`
	CacheReadTokens  int `json:"cache_read_tokens"`
	CacheWriteTokens int `json:"cache_write_tokens"`
}

// Add accumulates token counts from another Usage.
func (u *Usage) Add(o Usage) {
	u.InputTokens += o.InputTokens
	u.OutputTokens += o.OutputTokens
	u.CacheReadTokens += o.CacheReadTokens
	u.CacheWriteTokens += o.CacheWriteTokens
}

// MergeEcho folds a usage report that may re-echo fields already counted by an
// earlier event (Anthropic repeats the input side in message_start and
// message_delta): echoed input/cache fields take the max instead of summing,
// while output keeps accumulating. Emulations that report zeros in
// message_start and real counts only in message_delta are thereby recovered
// instead of lost.
func (u *Usage) MergeEcho(o Usage) {
	u.OutputTokens += o.OutputTokens
	if o.InputTokens > u.InputTokens {
		u.InputTokens = o.InputTokens
	}
	if o.CacheReadTokens > u.CacheReadTokens {
		u.CacheReadTokens = o.CacheReadTokens
	}
	if o.CacheWriteTokens > u.CacheWriteTokens {
		u.CacheWriteTokens = o.CacheWriteTokens
	}
}

// ToolSchema is a tool definition exposed to the model.
type ToolSchema struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"input_schema"`
}

// CompletionRequest is a single, provider-neutral model invocation.
type CompletionRequest struct {
	// System is the host-controlled system prompt, in segments. The SDK injects
	// no presets (design decision 1). Segments are joined with blank lines.
	System []string
	// DynamicBoundary is the index in System separating cacheable static prefix
	// from per-request dynamic content; providers may set a cache breakpoint
	// there (FR-02.2). 0 disables.
	DynamicBoundary int
	Messages        []Message
	Tools           []ToolSchema
	MaxTokens       int
	Temperature     *float64
	Stop            []string
	// Thinking overrides the provider's thinking mode for THIS request only:
	// "" inherits Config.ThinkingType; "enabled"/"disabled" force that mode.
	// Compaction's summary call sets "disabled" so the summarizer never spends
	// tokens on reasoning and never replays thinking blocks (which Anthropic
	// rejects when thinking is off).
	Thinking string
}
