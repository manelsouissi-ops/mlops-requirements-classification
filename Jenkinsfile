pipeline {
     agent {
        label 'fnfc-docker'
    }

    options {
        skipDefaultCheckout(true)
        timestamps()
    }

    triggers {
        githubPush()
    }

    stages {
        stage('Checkout develop') {
            steps {
                checkout scm
                script {
                    if (env.BRANCH_NAME && env.BRANCH_NAME != 'develop') {
                        error("This job is restricted to develop; got ${env.BRANCH_NAME}")
                    }
                }
            }
        }

        stage('Python environment and dependencies') {
            steps {
                sh '''
                    python3.13 -m venv .venv-ci
                    .venv-ci/bin/python -m pip install -r requirements.txt
                '''
            }
        }

        stage('Compile and unit tests') {
            steps {
                sh '''
                    .venv-ci/bin/python -m compileall -q api training tests
                    .venv-ci/bin/python -m pytest -q -m "not integration"
                '''
            }
        }

        stage('Docker build when available') {
            steps {
                sh '''
                    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
                        docker build -t fnfc-jenkins:${BUILD_NUMBER} .
                    else
                        echo "Docker build skipped: Docker CLI or daemon is unavailable on this agent."
                    fi
                '''
            }
        }
    }
}
