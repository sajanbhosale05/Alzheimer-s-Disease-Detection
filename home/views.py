from django.shortcuts import render
import pickle
import pandas as pd
# Create your views here.
from sklearn.preprocessing import MinMaxScaler


def index(request):
	return render(request,'input.html')

def pro(request):
	if request.method == 'POST':
		gender = int(request.POST['gender'])
		age = int(request.POST['age'])
		educ = int(request.POST['educ'])
		ses = float(request.POST['ses'])
		mmse = float(request.POST['mmse'])
		cdr = float(request.POST['cdr'])
		etiv = int(request.POST['etiv'])
		nwbv = float(request.POST['nwbv'])
		asf = float(request.POST['asf'])
		model = pickle.load(open("E:\\Hackathon\\ADDetectionCompleted\\trained_model\\Alzheimer_Detection_Model.sav", 'rb'))
		tst = pd.DataFrame({'M /F': [gender], 'Age': [age], 'EDUC': [educ], 'SES': [ses], 'MMSE': [mmse], 'CDR': [cdr], 'eTIV': [etiv],'nWBV': [nwbv], 'ASF': [asf]})
		scaler = MinMaxScaler().fit(tst)
		x_train_scaled = scaler.transform(tst)
		if gender == 1:
			gen = "Male"
		else:
			gen = "Female"
		result = model.predict(x_train_scaled)
		dv = result[0]
		prob = model.predict_proba(tst)
		y_prob = float(prob[0][0]) * 100
		n_prob = float(prob[0][1]) * 100

		if dv == 1:
			dec = "Dementia Behaviour Detected."
		else:
			dec = "No Dementia Behaviour detected during MRI Examination."

	return render(request,'welcome.html',{'gender':gen,'age':age,'educ':educ,'ses':ses,'mmsc':mmse,'cdr':cdr,'etiv':etiv,'nwbv':nwbv,'asf':asf,'des':dec})