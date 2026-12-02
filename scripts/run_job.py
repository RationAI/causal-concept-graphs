from kube_jobs import storage, submit_job


submit_job(
    job_name="project_name-job",
    username=...,
    image="cerit.io/rationai/base:2.0.6",
    cpu=1,
    memory="4Gi",
    public=False,
    script=[
        "git clone https://github.com/RationAI/project_name.git workdir",
        "cd workdir",
        "uv sync",
        "uv run -m project_name",
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
