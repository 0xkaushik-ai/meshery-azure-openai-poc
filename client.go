package azureopenai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	defaultTimeout      = 10 * time.Second
	azureOpenAIBasePath = "/openai/v1"
	maxResponseSize     = 1 << 20
)

var defaultAzureHostSuffixes = []string{
	".openai.azure.com",
	".services.ai.azure.com",
}

// Config contains non-secret Azure OpenAI connection metadata.
type Config struct {
	// BaseURL accepts either the resource endpoint or the complete v1 base URL.
	// Examples:
	//   https://example.openai.azure.com
	//   https://example.openai.azure.com/openai/v1
	BaseURL string

	// DefaultModel is the Azure deployment name passed as the model value.
	DefaultModel string

	// Timeout bounds both the HTTP client and the request context. Zero uses
	// the package default.
	Timeout time.Duration
}

// Credential contains secret Azure OpenAI authentication material.
type Credential struct {
	APIKey string
}

// HealthResult is returned after a successful connectivity check.
type HealthResult struct {
	Models []string
}

// ErrorKind gives callers a stable, secret-safe failure category.
type ErrorKind string

const (
	ErrorInvalidConfig ErrorKind = "invalidConfig"
	ErrorRequest       ErrorKind = "requestFailed"
	ErrorProvider      ErrorKind = "providerRejected"
	ErrorMalformed     ErrorKind = "malformedResponse"
)

// CheckError intentionally excludes response bodies, headers, credentials, and
// untrusted provider or transport messages from both its text and error chain.
type CheckError struct {
	Kind       ErrorKind
	StatusCode int
	err        error
}

func (e *CheckError) Error() string {
	if e.StatusCode != 0 {
		return fmt.Sprintf("azure OpenAI connectivity check failed: %s (status %d)", e.Kind, e.StatusCode)
	}
	return fmt.Sprintf("azure OpenAI connectivity check failed: %s", e.Kind)
}

func (e *CheckError) Unwrap() error {
	return e.err
}

// HostValidator allows sovereign-cloud or private-endpoint policies to be
// supplied without weakening the public Azure hostname defaults.
type HostValidator func(host string) error

type clientOptions struct {
	httpClient    *http.Client
	hostValidator HostValidator
}

// Option customizes Client construction.
type Option func(*clientOptions) error

// WithHTTPClient supplies a transport, which is useful for proxies and tests.
// The client is copied before its timeout and redirect policy are hardened.
func WithHTTPClient(httpClient *http.Client) Option {
	return func(options *clientOptions) error {
		if httpClient == nil {
			return errors.New("http client is required")
		}
		options.httpClient = httpClient
		return nil
	}
}

// WithHostValidator replaces the default public-Azure hostname policy.
func WithHostValidator(validator HostValidator) Option {
	return func(options *clientOptions) error {
		if validator == nil {
			return errors.New("host validator is required")
		}
		options.hostValidator = validator
		return nil
	}
}

// Client performs a narrow Azure OpenAI connectivity check. Secret material is
// private, is sent only in the api-key header, and is never included in errors.
type Client struct {
	baseURL      *url.URL
	defaultModel string
	apiKey       string
	httpClient   *http.Client
	timeout      time.Duration
}

// NewClient validates configuration and constructs a hardened client.
func NewClient(config Config, credential Credential, options ...Option) (*Client, error) {
	clientOptions := clientOptions{
		httpClient:    http.DefaultClient,
		hostValidator: validatePublicAzureHost,
	}
	for _, option := range options {
		if option == nil {
			return nil, invalidConfigError(errors.New("nil client option"))
		}
		if err := option(&clientOptions); err != nil {
			return nil, invalidConfigError(err)
		}
	}

	baseURL, err := normalizeBaseURL(config.BaseURL, clientOptions.hostValidator)
	if err != nil {
		return nil, invalidConfigError(err)
	}
	if strings.TrimSpace(config.DefaultModel) == "" {
		return nil, invalidConfigError(errors.New("default model is required"))
	}
	if strings.TrimSpace(credential.APIKey) == "" {
		return nil, invalidConfigError(errors.New("API key is required"))
	}

	timeout := config.Timeout
	if timeout == 0 {
		timeout = defaultTimeout
	}
	if timeout < 0 {
		return nil, invalidConfigError(errors.New("timeout must not be negative"))
	}

	hardenedHTTPClient := *clientOptions.httpClient
	hardenedHTTPClient.Timeout = timeout
	hardenedHTTPClient.CheckRedirect = func(_ *http.Request, _ []*http.Request) error {
		return errors.New("redirects are not allowed for Azure OpenAI connectivity checks")
	}

	return &Client{
		baseURL:      baseURL,
		defaultModel: strings.TrimSpace(config.DefaultModel),
		apiKey:       credential.APIKey,
		httpClient:   &hardenedHTTPClient,
		timeout:      timeout,
	}, nil
}

// Check calls Azure OpenAI's v1 models endpoint without sending a prompt or
// generated content. Provider response bodies are never copied into errors.
func (client *Client) Check(ctx context.Context) (HealthResult, error) {
	if ctx == nil {
		return HealthResult{}, &CheckError{Kind: ErrorRequest, err: errors.New("context is required")}
	}

	requestContext, cancel := context.WithTimeout(ctx, client.timeout)
	defer cancel()

	modelsURL := *client.baseURL
	modelsURL.Path = strings.TrimRight(modelsURL.Path, "/") + "/models"

	request, err := http.NewRequestWithContext(requestContext, http.MethodGet, modelsURL.String(), nil)
	if err != nil {
		return HealthResult{}, &CheckError{Kind: ErrorRequest, err: err}
	}
	request.Header.Set("api-key", client.apiKey)
	request.Header.Set("Accept", "application/json")
	request.Header.Set("User-Agent", "meshery-azure-openai-poc/1")

	response, err := client.httpClient.Do(request)
	if err != nil {
		return HealthResult{}, &CheckError{Kind: ErrorRequest, err: safeRequestCause(err)}
	}
	defer response.Body.Close()

	if response.StatusCode < http.StatusOK || response.StatusCode >= http.StatusMultipleChoices {
		return HealthResult{}, &CheckError{Kind: ErrorProvider, StatusCode: response.StatusCode}
	}

	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	body, err := io.ReadAll(io.LimitReader(response.Body, maxResponseSize+1))
	if err != nil || len(body) > maxResponseSize {
		return HealthResult{}, &CheckError{Kind: ErrorMalformed, err: errors.New("response exceeded the safe parsing limit")}
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		return HealthResult{}, &CheckError{Kind: ErrorMalformed, err: errors.New("response was not valid JSON")}
	}

	result := HealthResult{Models: make([]string, 0, len(payload.Data))}
	for _, model := range payload.Data {
		if model.ID != "" {
			result.Models = append(result.Models, model.ID)
		}
	}
	return result, nil
}

func invalidConfigError(_ error) error {
	return &CheckError{Kind: ErrorInvalidConfig}
}

func safeRequestCause(err error) error {
	switch {
	case errors.Is(err, context.Canceled):
		return context.Canceled
	case errors.Is(err, context.DeadlineExceeded):
		return context.DeadlineExceeded
	default:
		return nil
	}
}

func normalizeBaseURL(rawURL string, validateHost HostValidator) (*url.URL, error) {
	parsedURL, err := url.Parse(strings.TrimSpace(rawURL))
	if err != nil {
		return nil, fmt.Errorf("parse base URL: %w", err)
	}
	if parsedURL.Scheme != "https" {
		return nil, errors.New("base URL must use https")
	}
	if parsedURL.User != nil {
		return nil, errors.New("base URL must not contain embedded credentials")
	}
	if parsedURL.Hostname() == "" {
		return nil, errors.New("base URL host is required")
	}
	if parsedURL.Port() != "" && parsedURL.Port() != "443" {
		return nil, errors.New("base URL may only use the default HTTPS port")
	}
	if parsedURL.RawQuery != "" || parsedURL.Fragment != "" {
		return nil, errors.New("base URL must not contain a query or fragment")
	}

	cleanPath := strings.TrimRight(parsedURL.EscapedPath(), "/")
	switch cleanPath {
	case "":
		parsedURL.Path = azureOpenAIBasePath
	case azureOpenAIBasePath:
		parsedURL.Path = azureOpenAIBasePath
	default:
		return nil, fmt.Errorf("base URL path must be empty or %s", azureOpenAIBasePath)
	}
	parsedURL.RawPath = ""

	host := strings.ToLower(parsedURL.Hostname())
	if err := validateHost(host); err != nil {
		return nil, err
	}
	// Canonicalize the host and intentionally omit an explicit default port.
	parsedURL.Host = host

	return parsedURL, nil
}

func validatePublicAzureHost(host string) error {
	for _, suffix := range defaultAzureHostSuffixes {
		if len(host) > len(suffix) && strings.HasSuffix(host, suffix) {
			return nil
		}
	}
	return fmt.Errorf("base URL host %q is not a documented public Azure OpenAI endpoint", host)
}
