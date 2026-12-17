# The API with the model in use. Put the model in ./model first: see the README.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY model ./model
RUN useradd --no-create-home api
USER api
EXPOSE 8000
CMD ["uvicorn", "--factory", "company_activity.api:start", "--host", "0.0.0.0", "--port", "8000"]
