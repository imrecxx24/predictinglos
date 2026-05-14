from django.shortcuts import render,redirect
from django.contrib.auth.models import User
from django.contrib import messages
from django.contrib.auth import login ,logout,authenticate
from django.core.files.storage import default_storage


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import os
import joblib
import xgboost as xgb
from xgboost import XGBClassifier
import os
import joblib
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# Required for plotting
import matplotlib.pyplot as plt
import seaborn as sns

# Declare label list (used in your classification report & confusion matrix)
labels = ['short_stay', 'Long_stay']

# Create your views here.
def home(request):
    return render(request,'Home.html')

from django.shortcuts import render

def about(request):
    return render(request, 'about.html')

def register(request):
    if request.method == 'POST':
        First_Name = request.POST['name']
        Email = request.POST['email']
        username = request.POST['username']
        password = request.POST['password']
        confirmation_password = request.POST['cnfm_password']
        select_user=request.POST['role']
        if select_user=='admin':
            admin=True
        else:
            admin=False
        if password == confirmation_password:
            if User.objects.filter(username=username).exists():
                messages.error(request, 'Username already exists, please choose a different one.')
                return redirect('register')
            else:
                if User.objects.filter(email=Email).exists():
                    messages.error(request, 'Email already exists, please choose a different one.')
                    return redirect('register')
                else:
                    user = User.objects.create_user(
                        username=username,
                        password=password,
                        email=Email,
                        first_name=First_Name,
                        is_staff=admin
                    )
                    user.save()
                    return redirect('login')
        else:
            messages.error(request, 'Passwords do not match.')
        return render(request, 'register.html')
    return render(request, 'register.html')
def login_view(request):
    if request.method == "POST":
        username = request.POST.get('username')
        password = request.POST.get('password')
        if User.objects.filter(username=username).exists():
            user=User.objects.get(username=username)
            if user.check_password(password):
                user = authenticate(username=username,password=password)
                if user is not None:
                    login(request,user)
                    messages.success(request,'login successfull')
                    return redirect('/')
                else:
                   messages.error(request,'please check the Password Properly')
                   return redirect('login')
            else:
                messages.error(request,"please check the Password Properly")  
                return redirect('login') 
        else:
            messages.error(request,"username doesn't exist")
            return redirect('login')
    return render(request,'login.html')
def logout_view(request):
    logout(request)
    return redirect('login')

import os

# Ensure 'static/images' directory exists
os.makedirs(os.path.join('static', 'images'), exist_ok=True)
chart_path = os.path.join('static', 'images', 'performance_chart.png')


from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model

# Global variables
X = y = df = None
le = LabelEncoder()
labels = ['short_stay', 'Long_stay']

# ----------------- UPLOAD FUNCTION -----------------
def Upload_data(request):
    load = True
    global df

    if request.method == 'POST' and request.FILES.get('file'):
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)

        # Read uploaded file
        df = pd.read_csv(default_storage.path(file_path), low_memory=False)

        # Handle missing values: drop rows with nulls
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            df = df.dropna()

        # Handle duplicates: drop duplicate rows
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            df = df.drop_duplicates()

        # Delete file after reading
        default_storage.delete(file_path)

        # Preview uploaded data
        outdata = df.head(100)

        return render(request, 'prediction.html', {
            'predict': outdata.to_html(classes='table table-striped'),
            'missing': missing_count,
            'duplicates': duplicate_count
        })

    return render(request, 'prediction.html', {'upload': load})


#from sklearn.model_selection import train_test_split

def Split_data(request):
    global df, x_train, x_test, y_train, y_test

    if df is not None:
        # Split features (all columns except last) and target (last column)
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        # Train-test split
        x_train, x_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

        # Preview training data
        outdata = x_train.head(10)

        return render(request, 'prediction.html', {
            'split': outdata.to_html(classes='table table-striped'),
            'train_shape': x_train.shape,
            'test_shape': x_test.shape
        })

    return render(request, 'prediction.html', {'error': 'No dataset uploaded yet'})




precision = []
recall = []
fscore = []
accuracy = []
#function to calculate various metrics such as accuracy, precision etc
def calculateMetrics(algorithm, testY,predict):
    Labels = ['short_stay', 'Long_stay']
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100 
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    print(algorithm+' Accuracy    : '+str(a))
    print(algorithm+' Precision   : '+str(p))
    print(algorithm+' Recall      : '+str(r))
    print(algorithm+' FSCORE      : '+str(f))
    report=classification_report(predict, testY,target_names=labels)
    print('\n',algorithm+" classification report\n",report)
    conf_matrix = confusion_matrix(testY, predict) 
    plt.figure(figsize =(5, 5)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="Blues" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()
        
        
def train_lstm_view(request):
    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    # Ensure the model directory exists
    os.makedirs('model', exist_ok=True)

    # Define model path
    model_path = 'model/LSTM_model.h5'

    # Reshape x_train and x_test for LSTM input [samples, timesteps, features]
    if len(x_train.shape) == 2:
        x_train_r = np.reshape(x_train, (x_train.shape[0], 1, x_train.shape[1]))
        x_test_r = np.reshape(x_test, (x_test.shape[0], 1, x_test.shape[1]))
    else:
        x_train_r, x_test_r = x_train, x_test

    # Load model if it exists, else train a new one
    if os.path.exists(model_path):
        model = load_model(model_path)
        print("✅ Loaded existing LSTM model.")
    else:
        print("❌ Model not found. Training LSTM...")

        # Define LSTM model
        model = Sequential()
        model.add(LSTM(64, input_shape=(x_train_r.shape[1], x_train_r.shape[2]), return_sequences=False))
        model.add(Dense(1, activation='sigmoid'))  # Binary classification

        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        # Train model
        es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        model.fit(x_train_r, y_train, validation_split=0.2, epochs=30, batch_size=32, callbacks=[es])

        # Save trained model
        model.save(model_path)
        print("✅ LSTM model trained and saved successfully.")

    # Predict
    y_pred = model.predict(x_test_r)
    y_pred_classes = (y_pred > 0.5).astype(int).flatten()

    # Evaluate with shared metric function
    calculateMetrics("LSTM", y_pred_classes, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'LSTM',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })


def train_xgboost_view(request):
    global x_train, x_test, y_train, y_test

    if x_train is None or y_train is None:
        return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})

    # Ensure the model directory exists
    os.makedirs('model', exist_ok=True)

    # Define the model file path
    model_path = 'model/XGBoostClassifier.pkl'

    # Load model if it exists, else train new one
    if os.path.exists(model_path):
        xgb_model = joblib.load(model_path)
        print("✅ XGBoostClassifier model loaded successfully.")
    else:
        print("❌ Model not found. Training XGBoostClassifier...")

        # Train the model
        xgb_model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
        xgb_model.fit(x_train, y_train)

        # Save trained model
        joblib.dump(xgb_model, model_path)
        print("✅ XGBoostClassifier model trained and saved successfully.")

    # Predict and evaluate
    y_pred = xgb_model.predict(x_test)
    calculateMetrics("XGBoostClassifier", y_pred, y_test)

    return render(request, 'prediction.html', {
        'algorithm': 'XGBoostClassifier',
        'accuracy': f"{accuracy[-1]:.2f}%",
        'precision': f"{precision[-1]:.2f}%",
        'recall': f"{recall[-1]:.2f}%",
        'fscore': f"{fscore[-1]:.2f}%"
    })


import os
import pandas as pd
import matplotlib.pyplot as plt
from django.shortcuts import render

# Global metrics (must be filled when each model is trained/evaluated)
accuracy = []
precision = []
recall = []
fscore = []

def performance_summary_view(request):
    global accuracy, precision, recall, fscore

    algorithm_names = ["LSTM_model", "XGBoostClassifier"]

    # Ensure all models have been evaluated
    if len(accuracy) < len(algorithm_names):
        return render(request, 'prediction.html', {
            'error': '❌ Not all models have been evaluated yet.'
        })

    # Create table
    columns = ["Algorithm Name", "Precision", "Recall", "F1 Score", "Accuracy"]
    values = []
    for i in range(len(algorithm_names)):
        values.append([
            algorithm_names[i],
            round(precision[i], 2),
            round(recall[i], 2),
            round(fscore[i], 2),
            round(accuracy[i], 2)
        ])

    temp = pd.DataFrame(values, columns=columns)

    # Save plots in static/images
    static_images_dir = os.path.join('static', 'images')
    os.makedirs(static_images_dir, exist_ok=True)

    chart_path = os.path.join(static_images_dir, 'performance_chart.png')
    pie_path = os.path.join(static_images_dir, 'accuracy_pie.png')

    # --- 📊 Bar charts (Precision, Recall, F1, Accuracy) ---
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle("Performance Metrics of Different Models", fontsize=16, color="black")

    axs[0, 0].bar(temp["Algorithm Name"], temp["Precision"], color='skyblue')
    axs[0, 0].set_title("Precision", color="black")
    axs[0, 0].tick_params(axis='x', rotation=15)

    axs[0, 1].bar(temp["Algorithm Name"], temp["Recall"], color='orange')
    axs[0, 1].set_title("Recall", color="black")
    axs[0, 1].tick_params(axis='x', rotation=15)

    axs[1, 0].bar(temp["Algorithm Name"], temp["F1 Score"], color='green')
    axs[1, 0].set_title("F1 Score", color="black")
    axs[1, 0].tick_params(axis='x', rotation=15)

    axs[1, 1].bar(temp["Algorithm Name"], temp["Accuracy"], color='purple')
    axs[1, 1].set_title("Accuracy", color="black")
    axs[1, 1].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(chart_path)
    plt.close()

    # --- 📊 Pie chart for Accuracy comparison ---
    plt.figure(figsize=(6,6))
    plt.pie(
        temp["Accuracy"], 
        labels=temp["Algorithm Name"], 
        autopct='%1.1f%%', 
        startangle=140
    )
    plt.title("Accuracy Distribution Across Models", fontsize=14, color="black")
    plt.savefig(pie_path)
    plt.close()

    return render(request, 'prediction.html', {
        'table': temp.to_html(classes='table table-bordered table-hover', index=False),
        'chart_url': '/static/images/performance_chart.png',
        'pie_url': '/static/images/accuracy_pie.png'
    })


from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
import joblib

def predict_view(request):
    if request.method == 'POST' and request.FILES.get('file'):
        labels = ['short_stay', 'Long_stay']

        # Step 1: Save and read uploaded test file
        uploaded_file = request.FILES['file']
        file_path = default_storage.save(uploaded_file.name, uploaded_file)
        test = pd.read_csv(default_storage.path(file_path))
        default_storage.delete(file_path)

        # Step 2: Drop target column if present
        if 'length_of_stay_category' in test.columns:
            test = test.drop('length_of_stay_category', axis=1)

        # Step 3: Load trained XGBoost model
        model_path = 'model/XGBoostClassifier.pkl'
        if not os.path.exists(model_path):
            return render(request, 'prediction.html', {
                'error': '❌ Trained XGBoost model not found. Please train the model first.'
            })

        xgb_model = joblib.load(model_path)

        # Step 4: Predict
        prediction = xgb_model.predict(test)

        # Step 5: Map numeric predictions to labels
        predicted_labels = [labels[n] for n in prediction]

        # Step 6: Add predictions to dataframe
        test['prediction'] = prediction
        test['predicted_labels'] = predicted_labels

        # Step 7: Render predictions (first 100 rows)
        return render(request, 'prediction.html', {
            'predict': test.head(100).to_html(classes='table table-bordered', index=False)
        })

    # If GET request, render form
    return render(request, 'prediction.html', {'test': True})


