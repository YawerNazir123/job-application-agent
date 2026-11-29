FROM python:3.12-slim

WORKDIR /app

ENV PYTHONPATH=/app/src

COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY data ./data
COPY examples ./examples

RUN pip install --no-cache-dir -r requirements.txt

ENTRYPOINT ["python", "-m", "job_application_agent.cli"]
CMD ["--posting", "examples/sample-posting.txt", "--llm", "mock"]
