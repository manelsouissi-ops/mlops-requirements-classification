# Jenkins CI/CD Deployment Guide

## Overview

The FNFC project uses a dedicated Jenkins controller, a Linux build agent,
and a TLS-enabled Docker-in-Docker daemon.

The Jenkins pipeline runs dependency installation, source compilation,
unit tests, and Docker image construction.

## Prerequisites

- Docker Desktop with Linux containers
- Git
- Python 3.13
- Cloudflared for the optional GitHub webhook demonstration

## 1. Build the Jenkins images

Run from the repository root:

```powershell
docker build -f Jenkins.Dockerfile -t fnfc-jenkins-python:1.0 .
docker build -f JenkinsAgent.Dockerfile -t fnfc-jenkins-agent:1.0 .
```

## 2. Create the infrastructure

These commands are intended for a fresh deployment. Do not recreate
existing containers or delete existing data volumes unnecessarily.

```powershell
docker network create fnfc-ci
docker volume create jenkins_home
docker volume create fnfc-ci-certs
docker volume create fnfc-ci-docker

docker run -d --name fnfc-jenkins `
  --restart unless-stopped `
  --network fnfc-ci `
  -p 127.0.0.1:8080:8080 `
  -v jenkins_home:/var/jenkins_home `
  fnfc-jenkins-python:1.0

docker run -d --name fnfc-dind `
  --restart unless-stopped `
  --privileged `
  --network fnfc-ci `
  --network-alias docker `
  -e DOCKER_TLS_CERTDIR=/certs `
  -v fnfc-ci-certs:/certs/client `
  -v fnfc-ci-docker:/var/lib/docker `
  docker:29-dind
```

The Docker daemon is not published on a host port. The privileged
Docker-in-Docker container should be used only in an isolated,
trusted development environment.

## 3. Configure Jenkins

Open http://localhost:8080.

Complete the initial setup and install the Pipeline, Git and GitHub
plugins.

Create a permanent inbound agent with the following settings:

- Name: choose a unique agent name.
- Remote root directory: /home/jenkins/agent
- Executors: 1
- Label: fnfc-docker
- Launch method: Launch agent by connecting it to the controller.
- WebSocket: enabled.

Retrieve the agent-specific secret from Jenkins.

Never commit or publish this secret.

## 4. Start the dedicated build agent

In PowerShell, enter the agent name and its secret when prompted:

```powershell
$agentName = Read-Host "Jenkins agent name"
$secureSecret = Read-Host "Jenkins agent secret" -AsSecureString
$env:JENKINS_SECRET = [pscredential]::new("agent", $secureSecret).GetNetworkCredential().Password

docker run -d --name $agentName `
  --restart unless-stopped `
  --network fnfc-ci `
  -e JENKINS_URL=http://fnfc-jenkins:8080/ `
  -e JENKINS_AGENT_NAME=$agentName `
  -e JENKINS_SECRET `
  -e JENKINS_WEB_SOCKET=true `
  -e DOCKER_HOST=tcp://docker:2376 `
  -e DOCKER_TLS_VERIFY=1 `
  -e DOCKER_CERT_PATH=/certs/client `
  -v fnfc-ci-certs:/certs/client:ro `
  fnfc-jenkins-agent:1.0

Remove-Item Env:JENKINS_SECRET
```

Confirm that the agent is online in Jenkins, then verify its tools:

```powershell
docker exec $agentName python3.13 --version
docker exec $agentName docker info --format "{{.ServerVersion}}"
```

The agent credential is still accessible to administrators with Docker
inspection privileges. Restrict access to the Docker host.

## 5. Configure the pipeline

Create a Jenkins Pipeline job named FNFC-MLOps-Pipeline.

- Definition: Pipeline script from SCM
- SCM: Git
- Repository:
  https://github.com/manelsouissi-ops/mlops-requirements-classification.git
- Branch: */develop
- Script Path: Jenkinsfile
- Trigger: GitHub hook trigger for GITScm polling

Run the job manually once to validate the pipeline.

The Jenkinsfile selects the dedicated fnfc-docker agent.

## 6. Configure the secure GitHub webhook

The optional webhook demonstration uses Cloudflare Tunnel and
scripts/github_webhook_proxy.py.

The proxy verifies HMAC-SHA256 signatures, restricts the repository,
accepts push and ping events, and forwards develop pushes to Jenkins.

Generate a webhook secret locally:

```powershell
$env:GITHUB_WEBHOOK_SECRET = python -c "import secrets; print(secrets.token_hex(32))"
```

Start the proxy in a separate console while retaining the original
PowerShell session and its secret:

```powershell
python -c "import os,sys,subprocess; subprocess.Popen([sys.executable,'scripts/github_webhook_proxy.py'],env=os.environ.copy(),creationflags=subprocess.CREATE_NEW_CONSOLE)"
```

In another terminal, start Cloudflared:

```powershell
cloudflared tunnel --url http://127.0.0.1:8081
```

Configure the repository webhook:

- Payload URL: https://YOUR-TUNNEL.trycloudflare.com/github-webhook/
- Content type: application/json
- Secret: the same locally generated webhook secret
- SSL verification: enabled
- Events: push
- Active: enabled

To copy the secret without displaying it, use the original terminal:

```powershell
Set-Clipboard -Value $env:GITHUB_WEBHOOK_SECRET
```

Paste it into GitHub and clear the clipboard afterwards:

```powershell
Set-Clipboard -Value ""
```

Never expose Jenkins port 8080 directly through the public tunnel.

## 7. Validation results

The implementation was validated on December 26, 2026.

- Manual Jenkins build #3: SUCCESS.
- Dedicated agent: fnfc-build-agent-2.
- Unit tests: 10 passed, 1 integration test deselected.
- Docker image: fnfc-jenkins:3.
- GitHub webhook ping: HTTP 200.
- Local and public unauthorized endpoint tests: HTTP 403.
- Missing and invalid signature tests: HTTP 401.
- Automatic Jenkins build #4: SUCCESS.
- Trigger: GitHub push to develop.
- Tested commit: 32bfaf1.
- Docker image: fnfc-jenkins:4.

## 8. Limitations and security considerations

- The Cloudflare Quick Tunnel URL changes when restarted.
- The webhook proxy, tunnel and Jenkins must be running for automatic builds.
- Jenkins builds Docker images locally; GitHub Actions publishes to GHCR.
- Registry integration tests are separate from CI unit tests.
- The webhook proxy is an academic demonstration, not production hardened.
- Production deployment requires rate limiting, replay protection,
  stronger secret management and monitoring.
- Docker-in-Docker requires elevated container privileges.
- Base image tags are not pinned by immutable digests.
- The recorded deployment was tested on Windows with Docker Desktop.
