# Deploying the Telecom Anomaly Detection App

## 🚀 Quick Start (Local Deployment)

### 1. Install Requirements
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

---

## 🌐 Deploy to Streamlit Cloud (Free & Public)

### Prerequisites
- GitHub account
- Your repository pushed to GitHub

### Steps:

1. **Go to [Streamlit Cloud](https://streamlit.io/cloud)**

2. **Sign in with GitHub**

3. **Click "New app"**

4. **Fill in the details:**
   - Repository: `tadegbayi/Anomaly-Detection-on-Telecom-Data`
   - Branch: `main`
   - Main file path: `app.py`

5. **Click "Deploy"**

Your app will be live at: `https://[your-app-name].streamlit.app`

### Important Files for Deployment:
- ✅ `app.py` - Main application
- ✅ `requirements.txt` - Dependencies
- ✅ `best_model_IsolationForest.joblib` - Trained model
- ✅ `scaler.joblib` - Feature scaler
- ✅ `model_metadata.json` - Model information

---

## 🐳 Deploy with Docker (Optional)

### Create Dockerfile:
```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

### Build and Run:
```bash
docker build -t telecom-anomaly-app .
docker run -p 8501:8501 telecom-anomaly-app
```

---

## 📱 Other Deployment Options

### 1. **Heroku**
- Create `Procfile`: `web: streamlit run app.py --server.port=$PORT`
- Deploy via Heroku CLI

### 2. **AWS EC2**
```bash
# On EC2 instance
git clone your-repo
cd your-repo
pip install -r requirements.txt
nohup streamlit run app.py --server.port 8501 &
```

### 3. **Azure App Service**
- Use Azure CLI to deploy
- Configure Python 3.12 runtime

### 4. **Google Cloud Run**
- Build Docker image
- Push to Google Container Registry
- Deploy to Cloud Run

---

## 🔒 Security Considerations

For production deployment:

1. **Add authentication** (Streamlit has built-in auth)
2. **Set up HTTPS** (automatic on Streamlit Cloud)
3. **Limit file upload size** (already configured in app)
4. **Add rate limiting**
5. **Monitor usage and costs**

---

## 📊 App Features

✅ **File Upload** - Upload CSV files for prediction  
✅ **Real-time Predictions** - Instant anomaly detection  
✅ **Interactive Visualizations** - Charts and graphs  
✅ **Download Results** - Export predictions as CSV  
✅ **Filtering & Sorting** - Analyze results easily  
✅ **Summary Statistics** - Key metrics at a glance  

---

## 🆘 Troubleshooting

**App won't start:**
```bash
# Check if all files are present
ls -la

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

**Model not loading:**
- Ensure `best_model_IsolationForest.joblib` is in the same directory as `app.py`
- Check file permissions

**Memory issues:**
- Reduce sample size in preprocessing
- Use Streamlit Cloud's scaling options

---

## 📞 Support

For issues or questions:
- Check the [Streamlit Documentation](https://docs.streamlit.io/)
- Open an issue on GitHub
- Contact: [Your email/contact]

---

**🎉 Your app is now ready for deployment!**
