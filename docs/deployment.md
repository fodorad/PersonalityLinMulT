# Cloud deployment (GCP & AWS)

The REST server (`deploy/serve.py`, ONNX Runtime) is cloud-agnostic: one
container image, one model per instance (`MODEL_ID`, any of the six trained ids
in the README's Pretrained models table; the examples use `wavlm_best-ccc`).
**Nothing is running now**: the earlier Cloud Run deployment was torn down, and
the HF Space plus `pip install` are the live, free surfaces. Nothing is kept
running between sessions; this page is the full recipe to stand it up again
on **Google Cloud Run** or **AWS Lambda**, and to tear it down. No keys or
secrets live in this repository — authenticate interactively (below).

Model weights are public on the Hugging Face Hub and download on first
request, so no bucket, secret or token is needed.

## Prerequisites (both clouds)

- Docker with `buildx` (Apple Silicon: images are built `--platform linux/amd64`).
- A cloud account with billing enabled.
- Build the base image once: `make build-serve-docker`.
- Smoke-test locally before paying for anything:
  `make run-serve-docker MODEL=<model id>` (default `wavlm_best-ccc`), then
  `curl localhost:8080/ping`.

## Google Cloud Run

Scale-to-zero, public HTTPS URL, ~4 GiB is enough for every audio-only model
(`wavlm_*`, `egemaps_*`, `wavlm-egemaps_ccc`).

```bash
brew install --cask google-cloud-sdk            # or the Linux installer
gcloud auth login
gcloud projects create <PROJECT_ID>
gcloud billing projects link <PROJECT_ID> --billing-account=<BILLING_ACCOUNT_ID>
gcloud config set project <PROJECT_ID>

make gcloud-setup          GCP_PROJECT=<PROJECT_ID>                   # APIs + Artifact Registry repo
make push-serve-gcloud     GCP_PROJECT=<PROJECT_ID> MODEL=wavlm_best-ccc
make deploy-serve-cloudrun GCP_PROJECT=<PROJECT_ID> MODEL=wavlm_best-ccc
```

`gcloud billing accounts list` shows your billing account id. The deploy
prints the service URL; test with
`curl <URL>/ping` and `curl -F file=@clip.wav <URL>/predict_audio`.

Defaults: region `europe-west1` (`GCP_REGION=`), 2 vCPU, `--min-instances=0`,
`--max-instances=3`, unauthenticated. For `avt_best-ccc` pass
`SERVE_MEMORY=16Gi` (it OOMs below that, and costs real money per request).
Create a budget alert (Console → Billing → Budgets & alerts) as a safety net.

### Shut down (GCP)

```bash
make gcloud-teardown GCP_PROJECT=<PROJECT_ID> MODEL=wavlm_best-ccc   # service + image repo
# Strongest: delete everything in the project (30-day undo window)
gcloud projects delete <PROJECT_ID>
# Or just stop all billing but keep the project
gcloud billing projects unlink <PROJECT_ID>
```

## AWS Lambda

Container-image Lambda behind a Function URL: scale-to-zero, pay per
request, up to 10 GB memory. The [Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter)
(added by `deploy/Dockerfile.lambda`) lets the unchanged FastAPI app run
there.

```bash
brew install awscli                              # or the Linux installer
aws configure sso && aws sso login               # or `aws configure` with an IAM user; never commit keys
export AWS_REGION=eu-west-1                      # or pass AWS_REGION=... to make

make aws-setup                                   # ECR repo + Lambda execution role
make build-serve-docker MODEL=wavlm_best-ccc
make build-serve-lambda
make push-serve-aws        MODEL=wavlm_best-ccc
make deploy-serve-lambda   MODEL=wavlm_best-ccc  # prints the Function URL
```

If `create-function` fails with a role error, wait ~10 s and re-run. Test with
`curl <FUNCTION_URL>ping`.

Security/cost: the Function URL is **public** (no auth), like the Cloud Run
service. Concurrency is capped at 3 (`put-function-concurrency`, mirrors
`--max-instances=3`) to bound spend; for a private API change
`--auth-type` to `AWS_IAM` in the Makefile and drop the `add-permission`
statements. The Lambda Web Adapter is pinned to version 0.9.1 in
`deploy/Dockerfile.lambda`; pin by digest for stricter supply-chain control.

Limits and differences from Cloud Run:

- **6 MB request/response payload** on Function URLs: `/predict_audio` and
  `/predict_media` uploads must be small clips; use `/invocations` with
  pre-extracted features otherwise. For large uploads use ECS Fargate + ALB
  (always-on cost) or API Gateway + presigned S3 uploads.
- **Cold start**: first request downloads weights into `/tmp` (4 GB ephemeral
  storage configured) and can take minutes; the 900 s timeout covers it.
  Provisioned concurrency avoids it but bills while idle.
- `avt_best-ccc` needs >8 GiB: `LAMBDA_MEMORY=10240` (the Lambda maximum) may
  still be tight; prefer Fargate with 16 GB for that champion.
- Image size limit is 10 GB uncompressed; the serve image is ~6 GB.
- Create an AWS Budget alert (Billing → Budgets) as a safety net.

### Shut down (AWS)

```bash
make aws-teardown MODEL=wavlm_best-ccc   # Function URL, function, ECR repo, IAM role
```

## Cost sanity

Both platforms bill nothing when idle (no minimum instances, no provisioned
concurrency). Residual charges are image storage (~6 GB: cents per month) —
removed by the teardown targets.
