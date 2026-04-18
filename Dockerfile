FROM python:3.10-slim

WORKDIR /code

COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

COPY . .

# Dash apps on HF Spaces should run on port 7860
ENV PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]
