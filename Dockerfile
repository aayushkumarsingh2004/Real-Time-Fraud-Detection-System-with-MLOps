# 1. Start with a lightweight, invisible Linux computer that has Python pre-installed
FROM python:3.10-slim

# 2. Create a folder inside this new computer called /app
WORKDIR /app

# 3. Copy our packing list from your laptop into the /app folder
COPY requirements.txt .

# 4. Tell the mini-computer to install everything on the list
RUN pip install --no-cache-dir -r requirements.txt

# 5. Now, copy ALL our project files (app.py, the mlruns folder with the AI, etc.) into the box
COPY . .

# 6. Open port 8080 so the box can talk to the outside world
EXPOSE 8080

# 7. The final command: Turn on the API server just like you did in the terminal!
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]