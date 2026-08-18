# Meshery Azure OpenAI Connection Proof of Concept

This standalone Go module demonstrates the narrow backend boundary proposed for
Meshery's `azure-openai` model-provider Connection. It is intentionally kept
outside the Meshery checkout while the `design-required` parent issue is under
maintainer review.

## What it proves

- Azure resource endpoints are normalized to the current `/openai/v1` API base.
- Non-secret configuration (`baseUrl`, deployment name, timeout) is separated
  from the API-key credential.
- Connectivity uses `GET /openai/v1/models`; no prompt or generated design is
  transmitted.
- Requests require HTTPS, reject embedded credentials and redirects, and use a
  context-bound timeout.
- Public Azure hosts are allowlisted by default. A host-policy hook supports a
  future maintainer decision on sovereign-cloud or private endpoints.
- Errors expose stable categories and HTTP status codes without response bodies,
  headers, or API keys.

## Run the tests

```sh
go test ./...
go test -race ./...
go vet ./...
```

The tests cover endpoint normalization, unsafe configuration, request method and
headers, model parsing, redirects, non-2xx responses, cancellation, timeout, and
malformed provider output.

## Minimal usage

```go
package main

import (
	"context"
	"log"
	"os"

	azureopenai "github.com/0xkaushik-ai/meshery-azure-openai-poc"
)

func main() {
	client, err := azureopenai.NewClient(
		azureopenai.Config{
			BaseURL:     "https://example.openai.azure.com",
			DefaultModel: "my-azure-deployment",
		},
		azureopenai.Credential{APIKey: os.Getenv("AZURE_OPENAI_API_KEY")},
	)
	if err != nil {
		log.Fatal(err)
	}

	result, err := client.Check(context.Background())
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("Azure OpenAI connection is healthy; visible models: %v", result.Models)
}
```

`DefaultModel` is the Azure deployment name that will be passed as the model
value by a future inference action. The connectivity check does not submit a
prompt.

## Intended Meshery mapping

| Prototype | Meshery construct |
| --- | --- |
| `Config.BaseURL` | `Connection.metadata.baseUrl` |
| `Config.DefaultModel` | `Connection.metadata.defaultModel` |
| `Credential.APIKey` | `Credential.secret.apiKey` |
| `Client.Check` | provider-specific registration action |
| `CheckError` | MeshKit-compatible connectivity error |

The final upstream implementation will follow maintainer guidance from
<https://github.com/meshery/meshery/issues/20994#issuecomment-5331991075>.
