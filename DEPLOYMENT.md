# Deploy Churn Studio to Render

The repository includes a Python 3.11 Dockerfile, `render.yaml`, and a portable
production bundle under `deployment/bundle/`. The bundle contains the model
selected by validation ROC-AUC, its matching preprocessing and evaluation files,
and source data for automatic dashboard scoring and SHAP. Model names remain
hidden in the app. The development environment and training artifacts are
excluded from the Docker build context.

## Current status

The production bundle is exported and Linux x86-64 binary dependency resolution
has passed. Local tests verify artifact hashes, predictions, dashboard startup,
and SHAP using only production artifacts. Docker is not installed on the local
machine, so the actual Linux image build must still be verified on Render or
another Docker-enabled machine. No hosted service has been created yet.

The runtime requirements omit training packages and, for the current selected
tree model, TensorFlow. `xgboost-cpu` avoids unnecessary GPU dependencies.
`deployment/requirements.lock` pins the Linux-resolved dependency set.

## Publish the code

The configured Git remote is `https://github.com/rushberry02/dlproject.git` and
the current branch is `main`. Commit and push the deployment changes to a branch
you want to publish. Include these files and directories:

- `app.py`, `prediction_service.py`, `business_analytics.py`, `dashboard_views.py`, `data_pipeline.py`
- `.streamlit/config.toml`, `Dockerfile`, `.dockerignore`, `render.yaml`
- `deployment/bundle/`, `deployment/requirements.lock`, `deployment/requirements.txt`
- `deployment/start.py`, `deployment/manifest.json`

The bundle is intentionally tracked separately from ignored local comparison
runs. It includes source customer records, just as the existing repository does.
Do not include credentials, `venv/`, or local upload files. A prepared ZIP with
the deployment source and bundle can also be uploaded to a repository.

## Create the Render service

Connect your Render account and repository, then create a Blueprint from
`render.yaml`. Review the proposed service before applying it. The blueprint
selects the Free plan and disables automatic deployments. Free-instance resource
limits and cold starts can affect SHAP; inspect build logs and runtime memory
before deciding whether another instance size is needed.

Alternatively create a Web Service with:

| Setting | Value |
| --- | --- |
| Repository | `rushberry02/dlproject` |
| Branch | Your published deployment branch |
| Runtime | Docker |
| Dockerfile | `./Dockerfile` |
| Docker build context | `.` |
| Health check | `/_stcore/health` |
| Port environment variable | `PORT=10000` |

Use the image's default start command. It binds Streamlit to `0.0.0.0` and the
host-provided `PORT`. Keep Streamlit's default CORS/XSRF protections enabled.
Render supplies the public service URL after provisioning. Verify that the
dashboard shows 10,000 customers, customer prediction and SHAP work, CSV uploads
score successfully, and the quality tab has evaluation metrics.

The expanded 100,000-row CSV stays in development; production includes its
summary and distribution chart. It is not needed for the 10,000-row default
dashboard. User uploads are held in the active app session rather than written
to a persistent disk.

## Docker-enabled machine

```powershell
docker build -t churn-studio .
docker run --rm -p 8503:10000 churn-studio
```

Open `http://localhost:8503`. The image runs as a non-root user and exposes
`/_stcore/health` for health checks.

## Update the production model

After training, move the existing `deployment/bundle` aside, then run
`python prepare_deployment.py`. Resolve Linux requirements again and refresh
`deployment/requirements.lock` before rebuilding. The export chooses by validation
ROC-AUC and never uses test scores to rank candidates. If an ANN becomes the
winner, the generated direct runtime requirements will include TensorFlow CPU;
refreshing the lock is necessary before the next build.

Sources: [Render Docker](https://render.com/docs/docker),
[web services and port binding](https://render.com/docs/web-services),
[Blueprint configuration](https://render.com/docs/blueprint-spec),
[XGBoost CPU installation](https://xgboost.readthedocs.io/en/latest/install.html).
