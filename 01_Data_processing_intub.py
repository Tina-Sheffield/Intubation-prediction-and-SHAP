# -*- coding: utf-8 -*-
"""
This file is designed to process the medical data from MIMIC III. The output is a time series dataset.

1. Filter the adult patient ( 18 <= Age <= 200).
2. Filter the intubated adult patients.
3. Filter the  medical features of the intubated adult patients. Pivot the table.
4. PROCEED to hourly alignment and 7-hour sequence extraction. 
5. Data cleaning. filter the missing data, delete the Abnormal data. transfer the unit of the medical variables.

END
"""





import numpy as np
import pandas as pd
import os
import logging
import random
import matplotlib.pyplot as plt
from datetime import datetime


os.makedirs('./', exist_ok=True)
hist_bins_width=3 
N_timesteps=7


# Set the parameter for Logging function
Log_filename = datetime.now().strftime('./logfile_%H_%M_%S_%d_%m_%Y.log')
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',\
                    level=logging.DEBUG,\
                    filename=Log_filename,\
                    filemode='a')

logging.debug('%%%%%%%%%%%%%%%%%%%%%%%%% First run starts 12/06/2023 04 %%%%%%%%%%%%%%%%%%%%%%%%%%')





#%%% 1. filter the adult patient

patients_df = pd.read_csv("Patients.csv")
patients_df['DOB'] = pd.to_datetime(patients_df['DOB'], errors='coerce')
    
patients_admin = pd.read_csv("ADMISSIONS.csv")
patients_admin['ADMITTIME'] = pd.to_datetime(patients_admin['ADMITTIME'], errors='coerce')
     

# Merge to link DOB with admission time using subject_id
merged_cohort = pd.merge(patients_admin[['SUBJECT_ID', 'ADMITTIME']], patients_df[['SUBJECT_ID', 'DOB']], on='SUBJECT_ID', how='inner')
merged_cohort = merged_cohort.drop_duplicates(subset=['SUBJECT_ID'], keep = 'last')
    
# Calculate age by year to avoid overflow errors
merged_cohort['age_at_event'] =(merged_cohort['ADMITTIME'].values.astype('datetime64[D]') 
                                     - merged_cohort['DOB'].values.astype('datetime64[D]')).astype(float) / 365.25
   

 # Filter Age (18-200) and Output Valid ICUSTAY_IDs
valid_adult_cohort = merged_cohort[
        (merged_cohort['age_at_event'] >= 18) & 
        (merged_cohort['age_at_event'] <= 200)].copy()
    
valid_adult_cohort['age_at_event'] = valid_adult_cohort['age_at_event'].astype(int)
valid_adult_cohort.to_csv(os.getcwd()+'\\Valid_adult_ids.csv',index=False) 



#%%% 2. filter the intubated patients
# read the itemid for the selected features, read its abbreviation as feature names
InputFeatures = pd.read_csv(os.getcwd()+"\\InputFeatures.csv")
logging.debug('Finished reading the InputFeatures file')
N_features = len(InputFeatures) -3
intub_id = InputFeatures.loc[InputFeatures['LABEL']=='Intubation', 'ITEMID'].item()


intubation = pd.read_csv(os.getcwd()+"\\PROCEDUREEVENTS_MV.csv",usecols=["ICUSTAY_ID", "STARTTIME","ITEMID","VALUE"])
Range = pd.read_csv(os.getcwd()+"\\Range0609.csv", index_col = [0,1]) #-----0612AFTERNOON


# filter rows containing intubation
intubation = intubation[(intubation["ITEMID"] == intub_id)] #' | intubation["ITEMID"] == 224384)] # 224385 is the intubation ITEMID, 224384 is the Extubation ITEMID 

intubation = pd.merge(intubation, valid_adult_cohort[['SUBJECT_ID']],on='SUBJECT_ID', how='inner')

# sorting

intubation.loc[:, 'STARTTIME'] = pd.to_datetime(intubation['STARTTIME'].str.split(pat=":").str[0], format="%Y-%m-%d %H")
intubation=intubation.sort_values(by = ['ICUSTAY_ID', 'STARTTIME'], ascending=True).reset_index(drop=True)

intubation.to_csv(os.getcwd()+'\\1IntubationRaw.csv',index=False) # entire intubation records


#calculate the first time for a patient to get intubation, get a new dataframe for nonduplicated 
summary=[]
idd=0
for i in range (len(intubation)):
       if idd != intubation.iloc[i]['ICUSTAY_ID']:
              idd = intubation.iloc[i]['ICUSTAY_ID']
              summary.append(intubation.iloc[i,:])

intubation2 = pd.DataFrame(summary, columns =intubation.columns).reset_index(drop =True)

intubation2['STARTTIME'] = intubation2['STARTTIME'].dt.strftime("%d/%m/%Y %H")

intubation2.to_csv(os.getcwd()+'\\2IntubationOnlyFirstRecord.csv',index=False) # intubation records for the latest records for each patient
logging.debug('Finished processing the intubation DATA file')


#%%% 3. Filter the  medical features of the intubated adult patients. Pivot the table.

#read the csv file
raw = pd.read_csv(os.getcwd()+"\\CHARTEVENTS_1.csv",usecols=["ICUSTAY_ID","ITEMID","CHARTTIME","VALUE"])
#raw = pd.read_csv(os.getcwd()+"\\chartevents_test.csv",usecols=["ICUSTAY_ID","ITEMID","CHARTTIME","VALUE"])

logging.debug('Finished reading the chartevents DATA file')
#filter the patients who are intubated
raw1=raw[raw['ICUSTAY_ID'].isin(intubation2['ICUSTAY_ID'])].reset_index(drop=True)
raw1.to_csv(os.getcwd()+'\\3intuabationSubsampleRaw.csv',index=False)

logging.debug('Finished filtering intubated patents')


# append the intubated patients measurements event with the intubation information
intubation3 = intubation2.rename(columns={'STARTTIME':'CHARTTIME'})

raw2 = pd.concat([raw1, intubation3], ignore_index=True)

raw2=raw2[raw2['ITEMID'].isin(InputFeatures['ITEMID'])].reset_index(drop=True)

# unify datetime format
for i in range (len(raw2)):
    
    if i%1000000 == 0:
           logging.debug('Starting time Loop No. : {}'.format(i))
           
    # delete the minute information of the CHARTTIME values 
    temp = raw2.iloc[i]['CHARTTIME']
    temp = temp[:13]
    
    # Unify the format of time. if it is 'yyyy-mm-dd', transfer to 'dd/mm/yyyy'
    if temp[4]== "-":
        temp = temp[8:10] + "/" + temp[5:7] + "/" + temp[0:4] + temp[10:]
    
    # convert the string to datetime format
    raw2.at[i,'time'] = pd.to_datetime(temp, format="%d/%m/%Y %H") # convert time (string format) to time (datetime format)

logging.debug('The time Loop ends')


# sorting
raw2=raw2.sort_values(by = ['ICUSTAY_ID', 'time'], ascending=True).reset_index(drop=True)

# calculate the lentgh of stay (hours in total) to represent charttime
logging.debug('Start doing the dt_hour Loop ...')

idd = 0
delta = 0
# adding new column with integer format
raw2.loc[:,'dt_hour']= raw2.loc[:, 'ICUSTAY_ID']

# calculate the lenth of stay in the unit of hours for each patient
for i in range (len(raw2)):
       if i%1000000 == 0:
              logging.debug('Starting dt_hour Loop No. : {}'.format(i))
       newid = raw2.iloc[i]['ICUSTAY_ID']
       if idd != newid:
              delta = 0
              t1=raw2.iloc[i]['time']
              idd = newid
       else:
               t2 =raw2.iloc[i]['time']
               delta = int((t2-t1).total_seconds()/(60*60)) # 1h = 60 min * 60 senconds
               
       raw2.at[i,'dt_hour']=delta

raw2 = raw2.astype({'ITEMID': 'int32'})
raw2.to_csv(os.getcwd()+'\\4RawIntubatedWithdt.csv',index=False)
logging.debug('The dt_hour Loop ends')
  


# pivot table.change the medical variables into columns

# read the itemid for the selected features, read its abbreviation as feature names

raw2 = raw2.astype({'VALUE': 'float64','ICUSTAY_ID': 'int32'})

raw3 = pd.pivot_table(raw2, values = 'VALUE', index = ['ICUSTAY_ID', 'dt_hour',],
                      columns=['ITEMID'], aggfunc='mean', fill_value=0)



# select the requisite columns, change the column names from itemid to abbreviation
raw4 = raw3.filter(items = list(InputFeatures.loc[:]['ITEMID']))

tempColumnsNames=InputFeatures[InputFeatures['ITEMID'].isin(list(raw4.columns.values))]

raw4.columns = list(tempColumnsNames.loc[:]['ABBREVIATION'])

raw4 = raw4.reset_index(level=['ICUSTAY_ID', 'dt_hour'])
raw4 = raw4.astype({"ICUSTAY_ID": int, 'dt_hour': int })

# Merge the ABPs and NBPs to BPs, and merge the ABPd and NBPd to BPd
raw4['BPs'] = raw4['NBPs']
raw4['BPd'] = raw4['NBPd']

for i in range(len(raw4)):
    if (raw4.loc[i,'ABPs' ]>0) & (raw4.loc[i,'BPs']==0):
        raw4.at[i,'BPs'] = raw4.loc[i,'ABPs']
    if (raw4.loc[i,'ABPd' ]>0) & (raw4.loc[i,'BPd']==0):
        raw4.at[i,'BPd'] = raw4.loc[i,'ABPd']

raw5 = raw4.drop(columns = ['ABPs', 'ABPd', 'NBPs', 'NBPd'])

raw5.to_csv(os.getcwd()+'\\5IntubationSubsamplePivot.csv',index=False)
logging.debug('Return reshaped DataFrame organized by given index / column values')



#%%% 4. PROCEED to hourly alignment and 7-hour sequence extraction. 

raw5=raw5.sort_values(by = ['ICUSTAY_ID', 'dt_hour'], ascending=True).reset_index(drop=True)


raw6=pd.DataFrame()
count=pd.DataFrame()
idd=0
for i in range (len(raw5)):
       newid=int(raw5.loc[i]['ICUSTAY_ID'])
       if i%1000000 == 0:
              logging.debug('Starting count Loop No. : {}'.format(i))
       
       if idd != newid:
           newpatient = raw5[raw5['ICUSTAY_ID']==newid].reset_index(drop=True)
           changes = newpatient[newpatient.Intub >0].index[0]
           changes = changes +1               
           newpatient = newpatient.iloc[:changes,:]
          
           raw6 = pd.concat([raw6, newpatient],ignore_index= True)
           idd = newid

           N_hours = len(newpatient)
           newpatient.replace(0, np.nan, inplace = True)
           intub_count = newpatient.count()
           intub_count = intub_count.rdiv(N_hours)
           intub_count.replace([np.inf, -np.inf], 0, inplace=True)
           intub_count['N_hours'] = N_hours
           intub_count['Max_hours'] = newpatient['dt_hour'].max()
           intub_count =intub_count.fillna(0)
           intub_count.at['ICUSTAY_ID'] = newid
           intub_count = intub_count.to_frame().T
           
           count = pd.concat([count, intub_count],ignore_index= True)
count = count.round(1)
raw6.to_csv(os.getcwd()+'\\6Intubmeasurements_beforeintub.csv',index=False)
count.to_csv(os.getcwd()+'\\7count.csv',index=False)


#%%% draw the histogram to show the max_dt_hours for all the patients
x = count.loc[:]['Max_hours'].to_numpy()
y = np.arange(1,len(x)+1,1, dtype = int)
bins=np.arange(0, max(x)+hist_bins_width, hist_bins_width)

plt.figure(figsize=(int(round(max(x)/hist_bins_width/3)), 8))
counts, edges, bars=plt.hist(x,edgecolor='black', bins=bins )
plt.xticks(bins)
plt.xlabel('No. of hours stayed at ICU')
plt.ylabel('No. of patients')



for p in bars:
       height=p.get_height()
       percentage= str(int(height/len(count)*100))+"%"
       plt.annotate('{}'.format(percentage),xy=(p.get_x() + p.get_width() / 2, height),
                    xytext=(0, 3),textcoords="offset points",ha='center', va='bottom')
plt.margins(x=0.01)
plt.savefig(os.getcwd()+"\\13IntubationRecordsHist.svg")
plt.show()

#%%% calculate the number of id, lenth of stay, number of medical variables.

cc_mean = np.array(count.mean())
y =cc_mean[2:14]
y = y.round(1)
x = count.columns.values[2:14]

plt.figure(figsize = (10,6))
plt.bar(x,y,width = 0.5)
plt.xticks(rotation = 45, fontsize = 8)

plt.xlabel('Features')
plt.ylabel('Frequency of valid records (hour)')

for i in range(len(y)):
       plt.text(i-0.25,y[i]+0.1,y[i])
       
       
        
plt.savefig(os.getcwd()+"\\14MedicalVariablesMeanHour.svg")
plt.show


# trim the dataframe to have the same number of records for each patient -----0612AFTERNOON

raw6 = pd.read_csv(os.getcwd()+'\\6Intubmeasurements_beforeintub.csv')
raw6 = raw6.sort_values(by = ['ICUSTAY_ID', 'dt_hour'], ascending=False).reset_index(drop=True)
raw6 = raw6.drop(columns =['Intub'])

idd = 0
raw7 = pd.DataFrame()
Patient= pd.DataFrame()
new = pd.DataFrame()
newPatient= pd.DataFrame()

di_intub = {'Intub': [0, 0, 0, 0,0,0,1]}
di_hour = {'dt_hour': [0, 1, 2, 3,4,5,6]}
df_intub = pd.DataFrame(di_intub)
df_hour =pd.DataFrame(di_hour) 

for i in range(len(raw6)):
       newid = raw6.loc[i, 'ICUSTAY_ID']
       if idd != newid:
              patient = raw6[(raw6["ICUSTAY_ID"] == newid)]
              patient= patient.reset_index(drop=True)
              Max_dt = patient.loc[0,'dt_hour']
              Min_dt = patient['dt_hour'].tail(1).values[0]
              N_dt = len(patient)
              patient = patient.replace(to_replace=0, method = 'bfill')
              patient = patient.replace(to_replace=0, method = 'ffill')
              
              if Min_dt ==0:
                  patient.at[(N_dt-1),'dt_hour'] = 0
                  
              if Max_dt >=(N_timesteps-1):
                     new = pd.DataFrame(data = [[newid]+ [0]*(N_features+1)], columns = raw6.columns)
                     #for j in range(N_timesteps)):
                     for j in range(Max_dt-6, Max_dt+1):
                            if j in patient['dt_hour'].values:
                                new = patient[(patient["dt_hour"] ==j)]
                                new.loc[:,"dt_hour"] = j-Max_dt+6
                                new['Intub'] = 0
                                #newPatient = newPatient.append(new)
                                newPatient =pd.concat([newPatient, new],ignore_index= True)
                            else:
                                new.loc[:,"dt_hour"] = j-Max_dt+6 
                                new['Intub'] = 0
                                #newPatient= newPatient.append(new)
                                newPatient =pd.concat([newPatient, new],ignore_index= True)
                     newPatient = newPatient.replace(to_replace=0, method = 'bfill')
                     newPatient = newPatient.reset_index(drop= True)
                     newPatient.at[N_timesteps-1,"Intub"] = 1
                     newPatient.at[0, 'dt_hour'] = 0
                     #newPatient['Intub'] = df_intub

                     #raw7 = raw7.append(newPatient)
                     raw7 = pd.concat([raw7, newPatient],ignore_index= True)
                     newPatient = pd.DataFrame()
                     idd = newid
              
                     
raw7 = raw7.reset_index(drop= True)

#5. Data cleaning. filter the missing data, delete the Abnormal data. transfer the unit of the medical variables. 
# transfer units, 6temp from fahrenheit to celsius,  8PO2 and 2PCO2 from mmhg to kpa.
# set the measurements range according to the file Range0515

raw8 =raw7
# transfer units, 6temp from fahrenheit to celsius,  8PO2 and 2PCO2 from mmhg to kpa.
# set the measurements range according to the file Range0515
for i in range(len(raw8)):

       raw8.iat[i,2] = (raw8.iloc[i,2])*0.133
       raw8.iat[i,8] = (raw8.iloc[i,8])*0.133
       if raw8.iloc[i,6] > 40:
              raw8.iat[i,6] =(raw8.iloc[i,4] -32)/1.8 #temp unit transfer
       for j in range(N_features):
              if raw8.iloc[i,j+2] ==0:
                     raw8.iat[i,j+2] =random.randint(int(Range.iloc[4,j]),int(Range.iloc[5,j]))
              
              if raw8.iloc[i,j+2] <Range.iloc[2,j]:
                     raw8.iat[i,j+2] = Range.iloc[2,j]
                     if j ==1:
                            raw8.iat[i,j+2] =(Range.iloc[4,j]+Range.iloc[5,j])/2 # changed at 0620
              if raw8.iloc[i,j+2] >Range.iloc[3,j]:
                     raw8.iat[i,j+2] =Range.iloc[3,j]
                     if j ==1:
                            raw8.iat[i,j+2] =(Range.iloc[4,j]+Range.iloc[5,j])/2 # changed at 0620
              
raw8 = raw8.round(2)


raw8.to_csv(os.getcwd()+"\\IntubSample.csv", index =0)

raw9 = raw8.drop_duplicates(subset=['ICUSTAY_ID'])
N_nonintub = len(raw9)
print('The number of non_intubated patients is :', N_nonintub)



logging.debug('%%%%%%%%%%%%%%%%%%%%%%%%% First run starts 12/06/2023 04 %%%%%%%%%%%%%%%%%%%%%%%%%%')
