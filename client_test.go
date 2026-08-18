package azureopenai

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const testAPIKey = "azure-secret-value"

func TestNewClientNormalizesAzureV1BaseURL(t *testing.T) {
	t.Parallel()

	tests := []struct {
		rawURL string
		want   string
	}{
		{rawURL: "https://example.openai.azure.com", want: "https://example.openai.azure.com/openai/v1"},
		{rawURL: "https://example.openai.azure.com/", want: "https://example.openai.azure.com/openai/v1"},
		{rawURL: "https://EXAMPLE.openai.azure.com:443/openai/v1", want: "https://example.openai.azure.com/openai/v1"},
		{rawURL: "https://example.services.ai.azure.com/openai/v1/", want: "https://example.services.ai.azure.com/openai/v1"},
	}

	for _, test := range tests {
		test := test
		t.Run(test.rawURL, func(t *testing.T) {
			t.Parallel()
			client, err := NewClient(Config{BaseURL: test.rawURL, DefaultModel: "meshery-gpt"}, Credential{APIKey: testAPIKey})
			if err != nil {
				t.Fatalf("NewClient() error = %v", err)
			}
			if got := client.baseURL.String(); got != test.want {
				t.Fatalf("base URL = %q, want %q", got, test.want)
			}
		})
	}
}

func TestNewClientRejectsUnsafeConfiguration(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		config Config
		cred   Credential
	}{
		{name: "http", config: Config{BaseURL: "http://example.openai.azure.com", DefaultModel: "model"}, cred: Credential{APIKey: testAPIKey}},
		{name: "embedded credentials", config: Config{BaseURL: "https://user:pass@example.openai.azure.com", DefaultModel: "model"}, cred: Credential{APIKey: testAPIKey}},
		{name: "unknown host", config: Config{BaseURL: "https://attacker.example/openai/v1", DefaultModel: "model"}, cred: Credential{APIKey: testAPIKey}},
		{name: "non-default port", config: Config{BaseURL: "https://example.openai.azure.com:8443", DefaultModel: "model"}, cred: Credential{APIKey: testAPIKey}},
		{name: "unexpected path", config: Config{BaseURL: "https://example.openai.azure.com/admin", DefaultModel: "model"}, cred: Credential{APIKey: testAPIKey}},
		{name: "query", config: Config{BaseURL: "https://example.openai.azure.com?api-key=secret", DefaultModel: "model"}, cred: Credential{APIKey: testAPIKey}},
		{name: "missing model", config: Config{BaseURL: "https://example.openai.azure.com"}, cred: Credential{APIKey: testAPIKey}},
		{name: "missing key", config: Config{BaseURL: "https://example.openai.azure.com", DefaultModel: "model"}},
		{name: "negative timeout", config: Config{BaseURL: "https://example.openai.azure.com", DefaultModel: "model", Timeout: -time.Second}, cred: Credential{APIKey: testAPIKey}},
	}

	for _, test := range tests {
		test := test
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			_, err := NewClient(test.config, test.cred)
			assertCheckErrorKind(t, err, ErrorInvalidConfig)
			if strings.Contains(fmt.Sprint(err), testAPIKey) {
				t.Fatal("configuration error leaked the API key")
			}
		})
	}
}

func TestNewClientDoesNotMutateSuppliedHTTPClient(t *testing.T) {
	t.Parallel()

	original := &http.Client{Timeout: time.Minute}
	client, err := NewClient(
		Config{BaseURL: "https://example.openai.azure.com", DefaultModel: "model", Timeout: 3 * time.Second},
		Credential{APIKey: testAPIKey},
		WithHTTPClient(original),
	)
	if err != nil {
		t.Fatalf("NewClient() error = %v", err)
	}
	if original.Timeout != time.Minute || original.CheckRedirect != nil {
		t.Fatal("NewClient() mutated the supplied HTTP client")
	}
	if client.httpClient.Timeout != 3*time.Second || client.httpClient.CheckRedirect == nil {
		t.Fatal("constructed HTTP client was not hardened")
	}
}

func TestNewClientSupportsExplicitHostPolicy(t *testing.T) {
	t.Parallel()

	client, err := NewClient(
		Config{BaseURL: "https://aoai.internal.example", DefaultModel: "model"},
		Credential{APIKey: testAPIKey},
		WithHostValidator(func(host string) error {
			if host != "aoai.internal.example" {
				return fmt.Errorf("unexpected host %q", host)
			}
			return nil
		}),
	)
	if err != nil {
		t.Fatalf("NewClient() error = %v", err)
	}
	if got := client.baseURL.String(); got != "https://aoai.internal.example/openai/v1" {
		t.Fatalf("base URL = %q, want private endpoint", got)
	}
}

func TestCheckUsesModelsEndpointAndAPIKeyHeader(t *testing.T) {
	t.Parallel()

	transport := roundTripFunc(func(request *http.Request) (*http.Response, error) {
		if request.Method != http.MethodGet {
			t.Errorf("method = %s, want GET", request.Method)
		}
		if request.URL.String() != "https://example.openai.azure.com/openai/v1/models" {
			t.Errorf("URL = %s, want Azure v1 models endpoint", request.URL)
		}
		if request.Header.Get("api-key") != testAPIKey {
			t.Error("api-key header was not forwarded")
		}
		if request.Header.Get("Accept") != "application/json" {
			t.Error("Accept header was not application/json")
		}
		return testResponse(request, http.StatusOK, `{"data":[{"id":"deployment-one"},{"id":"deployment-two"}]}`), nil
	})

	client := newTestClient(t, transport, 0)
	result, err := client.Check(context.Background())
	if err != nil {
		t.Fatalf("Check() error = %v", err)
	}
	if got, want := strings.Join(result.Models, ","), "deployment-one,deployment-two"; got != want {
		t.Fatalf("models = %q, want %q", got, want)
	}
}

func TestCheckRejectsRedirectsWithoutForwardingCredential(t *testing.T) {
	t.Parallel()

	var requests atomic.Int32
	transport := roundTripFunc(func(request *http.Request) (*http.Response, error) {
		requests.Add(1)
		response := testResponse(request, http.StatusTemporaryRedirect, "")
		response.Header.Set("Location", "https://attacker.example/collect")
		return response, nil
	})

	client := newTestClient(t, transport, 0)
	_, err := client.Check(context.Background())
	assertCheckErrorKind(t, err, ErrorRequest)
	if requests.Load() != 1 {
		t.Fatalf("transport requests = %d, want 1", requests.Load())
	}
	if strings.Contains(err.Error(), testAPIKey) {
		t.Fatal("redirect error leaked the API key")
	}
}

func TestCheckReturnsSanitizedProviderError(t *testing.T) {
	t.Parallel()

	transport := roundTripFunc(func(request *http.Request) (*http.Response, error) {
		return testResponse(request, http.StatusUnauthorized, `{"error":"invalid key `+testAPIKey+`"}`), nil
	})
	client := newTestClient(t, transport, 0)
	_, err := client.Check(context.Background())
	assertCheckErrorKind(t, err, ErrorProvider)
	if strings.Contains(err.Error(), testAPIKey) {
		t.Fatal("provider error leaked the API key or response body")
	}

	var checkError *CheckError
	if !errors.As(err, &checkError) || checkError.StatusCode != http.StatusUnauthorized {
		t.Fatalf("status code = %d, want %d", checkError.StatusCode, http.StatusUnauthorized)
	}
}

func TestCheckSanitizesTransportErrors(t *testing.T) {
	t.Parallel()

	transport := roundTripFunc(func(*http.Request) (*http.Response, error) {
		return nil, errors.New("transport accidentally included " + testAPIKey)
	})
	client := newTestClient(t, transport, 0)
	_, err := client.Check(context.Background())
	assertCheckErrorKind(t, err, ErrorRequest)
	assertErrorChainOmits(t, err, testAPIKey)
}

func TestCheckHonorsTimeout(t *testing.T) {
	t.Parallel()

	transport := roundTripFunc(func(request *http.Request) (*http.Response, error) {
		<-request.Context().Done()
		return nil, request.Context().Err()
	})
	client := newTestClient(t, transport, 20*time.Millisecond)
	_, err := client.Check(context.Background())
	assertCheckErrorKind(t, err, ErrorRequest)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("error = %v, want context deadline exceeded", err)
	}
}

func TestCheckHonorsCancellation(t *testing.T) {
	t.Parallel()

	transport := roundTripFunc(func(request *http.Request) (*http.Response, error) {
		<-request.Context().Done()
		return nil, request.Context().Err()
	})
	client := newTestClient(t, transport, 0)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := client.Check(ctx)
	assertCheckErrorKind(t, err, ErrorRequest)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v, want context canceled", err)
	}
}

func TestCheckRejectsNilContext(t *testing.T) {
	t.Parallel()

	client := newTestClient(t, roundTripFunc(func(*http.Request) (*http.Response, error) {
		t.Fatal("transport should not be called for a nil context")
		return nil, nil
	}), 0)
	_, err := client.Check(nil)
	assertCheckErrorKind(t, err, ErrorRequest)
}

func TestCheckRejectsMalformedJSONWithoutEchoingBody(t *testing.T) {
	t.Parallel()

	transport := roundTripFunc(func(request *http.Request) (*http.Response, error) {
		return testResponse(request, http.StatusOK, "not-json-"+testAPIKey), nil
	})
	client := newTestClient(t, transport, 0)
	_, err := client.Check(context.Background())
	assertCheckErrorKind(t, err, ErrorMalformed)
	if strings.Contains(err.Error(), testAPIKey) {
		t.Fatal("malformed response error leaked the response body")
	}
}

func TestCheckRejectsTrailingJSONContent(t *testing.T) {
	t.Parallel()

	transport := roundTripFunc(func(request *http.Request) (*http.Response, error) {
		return testResponse(request, http.StatusOK, `{"data":[]} trailing-content`), nil
	})
	client := newTestClient(t, transport, 0)
	_, err := client.Check(context.Background())
	assertCheckErrorKind(t, err, ErrorMalformed)
}

func TestCheckRejectsOversizedResponse(t *testing.T) {
	t.Parallel()

	transport := roundTripFunc(func(request *http.Request) (*http.Response, error) {
		return testResponse(request, http.StatusOK, strings.Repeat("x", maxResponseSize+1)), nil
	})
	client := newTestClient(t, transport, 0)
	_, err := client.Check(context.Background())
	assertCheckErrorKind(t, err, ErrorMalformed)
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (roundTrip roundTripFunc) RoundTrip(request *http.Request) (*http.Response, error) {
	return roundTrip(request)
}

func testResponse(request *http.Request, statusCode int, body string) *http.Response {
	return &http.Response{
		StatusCode: statusCode,
		Status:     fmt.Sprintf("%d %s", statusCode, http.StatusText(statusCode)),
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(body)),
		Request:    request,
	}
}

func newTestClient(t *testing.T, transport http.RoundTripper, timeout time.Duration) *Client {
	t.Helper()

	client, err := NewClient(
		Config{BaseURL: "https://example.openai.azure.com", DefaultModel: "meshery-test", Timeout: timeout},
		Credential{APIKey: testAPIKey},
		WithHTTPClient(&http.Client{Transport: transport}),
	)
	if err != nil {
		t.Fatalf("NewClient() error = %v", err)
	}
	return client
}

func assertCheckErrorKind(t *testing.T, err error, want ErrorKind) {
	t.Helper()
	if err == nil {
		t.Fatalf("error = nil, want kind %s", want)
	}
	var checkError *CheckError
	if !errors.As(err, &checkError) {
		t.Fatalf("error type = %T, want *CheckError", err)
	}
	if checkError.Kind != want {
		t.Fatalf("error kind = %s, want %s", checkError.Kind, want)
	}
}

func assertErrorChainOmits(t *testing.T, err error, secret string) {
	t.Helper()
	for current := err; current != nil; current = errors.Unwrap(current) {
		if strings.Contains(current.Error(), secret) {
			t.Fatal("error chain leaked secret material")
		}
	}
}
