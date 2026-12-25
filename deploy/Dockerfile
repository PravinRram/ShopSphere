# ShopSphere purchase-scoring service — deployed to Azure Container Apps, image on Docker Hub.
#
# The image contains the real model: 25 PyTorch checkpoints and the frozen feature pack, with
# inference running per request. It does not contain the database, which stays local (258 MB of
# raw data, and the repo rule forbids committing it).
#
# Build inputs are all pinned. REPO_SHA fixes the version of the scoring package, so the service
# cannot silently drift from the code that produced the reported numbers.
FROM python:3.13-slim

ARG REPO_SHA
ARG BUNDLE_URL=https://github.com/PravinRram/ShopSphere/releases/download/egus-e8-v1/e8_v1.zip
ARG PACK_URL=https://github.com/PravinRram/ShopSphere/releases/download/egus-e8-v1/feature_pack.zip
ARG SCORES_URL=https://github.com/PravinRram/ShopSphere/releases/download/egus-e8-v1/scores_e8_v1.csv
ARG TIERS_URL=https://github.com/PravinRram/ShopSphere/releases/download/egus-e8-v1/customer_tier.csv

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl unzip ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple -r requirements.txt

# The scoring package, taken from one pinned commit rather than copied in, so the image states
# exactly which version of the model code it is running.
#
# --strip-components=1 because GitHub names the tarball's top folder after the FULL 40-character
# SHA even when given a short one, so a path built from $REPO_SHA would break on a short SHA.
RUN test -n "$REPO_SHA" || (echo "REPO_SHA build arg is required" && exit 1)
RUN curl -fsSL "https://github.com/PravinRram/ShopSphere/archive/${REPO_SHA}.tar.gz" -o /tmp/repo.tgz \
 && mkdir -p /tmp/repo \
 && tar -xzf /tmp/repo.tgz -C /tmp/repo --strip-components=1 \
 && cp -r /tmp/repo/models/egus/src/shopsphere_dl /app/shopsphere_dl \
 && rm -rf /tmp/repo.tgz /tmp/repo
# Fail the BUILD, with a reason, if REPO_SHA is too old for this bundle -- otherwise the image
# builds fine and then dies at startup with an error that says nothing useful. It needs the
# deploy change (predict.load_models) and, for e8_v1, the A4 duration fix (sequences.numeric_columns,
# PR #20), without which the 10-number events of an E8 bundle cannot be read.
RUN python -c "import sys; sys.path.insert(0, '/app'); from shopsphere_dl.predict import load_models" \
 || (echo "REPO_SHA=$REPO_SHA predates the deploy change (no predict.load_models)." \
          "Use a commit from after the deploy PR merged." && exit 1)
RUN python -c "import sys; sys.path.insert(0, '/app'); from shopsphere_dl.sequences import numeric_columns" \
 || (echo "REPO_SHA=$REPO_SHA predates the A4 duration fix (PR #20), which an e8_v1 bundle needs." \
          "Use a commit from after PR #20 merged." && exit 1)
RUN python -c "import sys; sys.path.insert(0, '/app'); from shopsphere_dl import whatif, uplift; whatif.WhatIf.values" \
 || (echo "REPO_SHA=$REPO_SHA has no WhatIf.values, which GET /features/{id} needs." \
          "Use the main commit this Dockerfile is on." && exit 1)

# Weights, feature pack and precomputed scores. Never committed: they are published on the
# GitHub Release and pulled here, so there is one source of truth for them.
RUN mkdir -p /app/artifacts \
 && curl -fsSL "$BUNDLE_URL"  -o /tmp/bundle.zip && unzip -q /tmp/bundle.zip -d /app/artifacts \
 && curl -fsSL "$PACK_URL"    -o /tmp/pack.zip   && unzip -q /tmp/pack.zip   -d /app/artifacts \
 && curl -fsSL "$SCORES_URL"  -o /app/artifacts/scores.csv \
 && curl -fsSL "$TIERS_URL"   -o /app/artifacts/customer_tier.csv \
 && rm -f /tmp/bundle.zip /tmp/pack.zip \
 && ls -la /app/artifacts
# Each release zip must unpack to one top folder: e8_v1/ (matching BUNDLE_DIR below) and
# feature_pack/. A zip made from inside the folder unpacks flat, which would otherwise only show
# up at startup as a missing manifest.
RUN test -f /app/artifacts/e8_v1/manifest.json && test -f /app/artifacts/feature_pack/manifest.json \
 || (echo "release zips must each contain one top folder: e8_v1/ and feature_pack/" \
     && ls -R /app/artifacts | head -20 && exit 1)

COPY app/ /app/app/

# MAX_BATCH caps POST /scores. With app/main.py scoring one request at a time, 256 customers per
# batch, it keeps the 2 GiB Azure container safe (measurements: DEPLOYMENT.md decision 19). The code
# default stays 5,000; this makes the image safe even if the platform setting is forgotten.
ENV PYTHONPATH=/app \
    BUNDLE_DIR=/app/artifacts/e8_v1 \
    PACK_DIR=/app/artifacts/feature_pack \
    SCORES_CSV=/app/artifacts/scores.csv \
    TIERS_CSV=/app/artifacts/customer_tier.csv \
    MODEL_VERSION=e8_v1 \
    MAX_BATCH=1000

EXPOSE 7860
# Startup re-hashes every feature-pack file against its manifest and the tier file against the hash
# pinned in app/pack.py, checks the pack was built with
# the bundle's duration setting, and asserts the event vocabulary still matches the bundle, so a
# mismatched artifact fails loudly here rather than quietly serving wrong numbers.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
