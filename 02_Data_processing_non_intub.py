# -*- coding: utf-8 -*-

"""
This file is designed to process the medical data from MIMIC III. The output is a time series dataset.

1. Filter the non-intubated adult patients.
2. PROCEED to hourly alignment and 7-hour sequence extraction. 
3. Filter the medical features of the intubated adult patients. Pivot the table.
4. Data cleaning. filter the missing data, delete the Abnormal data. transfer the unit of the medical variables.

END
"""

import numpy as np
import pandas as pd
import os
import logging
import matplotlib.pyplot as plt
from datetime import datetime
import random

#clear = lambda: os.system('cls')  # On Windows System
#clear()
#plt.close('all')

os.makedirs('./', exist_ok=True)
N_timesteps = 7


# Set the parameter for Logging function
Log_filename = datetime.now().strftime('./logfile_%H_%M_%S_%d_%m_%Y.log')
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',\
                    level=logging.DEBUG,\
                    filename=Log_filename,\
                    filemode='a')

logging.debug('%%%%%%%%%%%%%%%%%%%%%%%%% First run starts 24/04/2023 01 %%%%%%%%%%%%%%%%%%%%%%%%%%')

#%%% 1. Filter the non-intubated adult patients.

raw = pd.read_csv(os.getcwd()+"\CHARTEVENTS_1.csv",usecols=["SUBJECT_ID", "ICUSTAY_ID","ITEMID","CHARTTIME","VALUE"])
valid_adult = pd.read_csv(os.getcwd()+"\Valid_adult_ids.csv")
raw = pd.merge(raw, valid_adult_cohort[['SUBJECT_ID']], on='SUBJECT_ID', how='inner')
raw = raw.drop(columns="SUBJECT_ID")

logging.debug('Finished reading the DATA file')


# read the itemid for the selected features, read its abbreviation as feature names
InputFeatures = pd.read_csv(os.getcwd()+"\InputFeatures.csv")
N_features = len(InputFeatures) -3
logging.debug('Finished reading the InputFeatures file')

intubation2 = pd.read_csv(os.getcwd()+"\IntubSample.csv")

Range = pd.read_csv(os.getcwd()+"\\Range0609.csv", index_col = [0,1])
units =["kPa", "/", "%", "insp/min","°C","/", "kPa","bpm", "mmHg","mmHg"]

#delete the unnecessary columns
raw1=raw[raw['ITEMID'].isin(InputFeatures['ITEMID'])].reset_index(drop=True)
raw2 = raw1.dropna(subset=['ICUSTAY_ID']).reset_index(drop=True)

firstid = raw2['ICUSTAY_ID'].iloc[0]
lastid = raw2['ICUSTAY_ID'].iloc[-1]



logging.debug('Finished droping lines without ICUSTAY_ID')

raw2 = raw2.reset_index(drop = True)

#%%% 2. PROCEED to hourly alignment and 7-hour sequence extraction. 
# unify datetime format. There is a special time format "2135-08-35 08:00:00" which is different from others such as '23/09/2125 09:27:00"

for i in range (len(raw2)):
    
    if i%1000000 == 0:
           logging.debug('Starting time Loop No. : {}'.format(i))
           print('Starting time Loop No. : {}'.format(i))
           
    # delete the minute information of the CHARTTIME values 
    temp = raw2.loc[i]['CHARTTIME']
    temp = temp[:13]
    
    # Unify the format of time. if it is 'yyyy-mm-dd', transfer to 'dd/mm/yyyy'
    if temp[4]== "-":
        temp = temp[8:10] + "/" + temp[5:7] + "/" + temp[0:4] + temp[10:]
    
    # convert the string to datetime format
    raw2.at[i,'CHARTTIME'] = pd.to_datetime(temp, format="%d/%m/%Y %H") # convert time (string format) to time (datetime format)

logging.debug('The time Loop ends')


# sorting. change the time format to datetime, and sort the file according to ICUSTAY_ID and charttime

raw2=raw2.sort_values(by = ['ICUSTAY_ID', 'CHARTTIME'], ascending=True).reset_index(drop=True)
raw2 = raw2.astype({'VALUE': 'float64'})

logging.debug('Sort out values done')

# calculate the lentgh of stay (hours in total) to represent charttime

id = 0
delta = 0
# adding new column with integer format
raw2.loc[:,'dt_hour']= raw2.loc[:, 'ICUSTAY_ID']

# split the charttime to have the date, 
for i in range (len(raw2)):
       if i%1000000 == 0:
              logging.debug('Starting dt_hour Loop No. : {}'.format(i))
              print('Starting dt_hour Loop No. : {}'.format(i))
       if id != raw2.loc[i]['ICUSTAY_ID']:
              id = raw2.loc[i]['ICUSTAY_ID']
              delta = 0
              t1=raw2.loc[i]['CHARTTIME']
       else:
               t2 =raw2.iloc[i]['CHARTTIME']
               delta = int((t2-t1).total_seconds()/(60*60)) # 1h = 60 min * 60 senconds
       raw2.at[i,'dt_hour']=delta

raw2 = raw2.astype({'ITEMID': 'int32'})
logging.debug('The dt_hour Loop ends')


#%%% 3. Filter the medical features of the intubated adult patients. Pivot the table.

# Return reshaped DataFrame organized by given index / column values.

raw2=raw2[raw2['ITEMID'].isin(InputFeatures['ITEMID'])].reset_index(drop=True)
raw3 = pd.pivot_table(raw2, values = 'VALUE', index = ['ICUSTAY_ID', 'dt_hour'], columns=['ITEMID'], aggfunc=np.mean, fill_value=0)


# select the requisite columns
raw4 = raw3.filter(items = list(InputFeatures.loc[:]['ITEMID']))


tempColumnsNames=InputFeatures[InputFeatures['ITEMID'].isin(list(raw4.columns.values))]

raw4.columns = list(tempColumnsNames.loc[:]['ABBREVIATION'])
logging.debug('Return reshaped DataFrame organized by given index / column values')

#convert the index to column
raw4 = raw4.reset_index(level=['ICUSTAY_ID', 'dt_hour'])
raw4 = raw4.astype({"ICUSTAY_ID": int, 'dt_hour': int })


# Merge the ABPs and NBPs to SBP, and merge the ABPd and NBPd to DBP
raw4['SBP'] = raw4['NBPs']
raw4['DBP'] = raw4['NBPd']

for i in range(len(raw4)):
    if (raw4.loc[i,'ABPs' ]>0) & (raw4.loc[i,'SBP']==0):
        raw4.at[i,'SBP'] = raw4.loc[i,'ABPs']
    if (raw4.loc[i,'ABPd' ]>0) & (raw4.loc[i,'DBP']==0):
        raw4.at[i,'DBP'] = raw4.loc[i,'ABPd']

raw5 = raw4.drop(columns = ['ABPs', 'ABPd', 'NBPs', 'NBPd'])


logging.debug('Export the subsample file')



raw6 = raw5[~raw5['ICUSTAY_ID'].isin(intubation2['ICUSTAY_ID'])].reset_index(drop=True)
raw6 = raw6.sort_values(by = ['ICUSTAY_ID', 'dt_hour'], ascending=False).reset_index(drop=True)


idd = 0
raw7 = pd.DataFrame()
Patient= pd.DataFrame()
new = pd.DataFrame()
newPatient= pd.DataFrame()

for i in range(len(raw6)):
       newid = raw6.loc[i, 'ICUSTAY_ID']
       if idd != newid:
              patient = raw6[(raw6["ICUSTAY_ID"] == newid)]
              patient= patient.reset_index(drop=True)
              
              if patient.loc[0,'dt_hour']>=(N_timesteps-1):
                     new = pd.DataFrame(data = [[newid]+ [0]*(N_features+1)])
                     for j in range(N_timesteps):
                            if j in patient['dt_hour'].values:
                                new = patient[(patient["dt_hour"] ==j)]
                                newPatient = newPatient.append(new)
                            else:
                                new.at[:,"dt_hour"] = j
                                newPatient= newPatient.append(new)
                     newPatient = newPatient.replace(to_replace=0, method = 'bfill')
                     newPatient = newPatient.replace(to_replace=0, method = 'ffill')
                     newPatient.iat[0,1]=0
              raw7 = raw7.append(newPatient)
              newPatient = pd.DataFrame()
              idd = newid
                     
raw7 = raw7.reset_index(drop= True)

#%%% 4. clean data
# transfer units, 6temp from fahrenheit to celsius,  8PO2 and 2PCO2 from mmhg to kpa.
# set the measurements range according to the file Range0515

raw8 =raw7
# transfer units, 6temp from fahrenheit to celsius,  8PO2 and 2PCO2 from mmhg to kpa.
# set the measurements range according to the file Range0515
for i in range(len(raw8)):

       raw8.iat[i,2] = (raw8.iloc[i,2])*0.133
       raw8.iat[i,8] = (raw8.iloc[i,8])*0.133
       if raw8.iloc[i,6] > 40:
              raw8.iat[i,6] =(raw8.iloc[i,4] -32)/1.8
       for j in range(N_features):
              if raw8.iloc[i,j+2] ==0:
                     raw8.iat[i,j+2] =random.randint(int(Range.iloc[4,j]),int(Range.iloc[5,j]))
              if raw8.iloc[i,j+2] <Range.iloc[2,j]:
                     raw8.iat[i,j+2] = Range.iloc[2,j]
                     if j ==1:
                            raw8.iat[i,j+2] =(Range.iloc[4,j]+Range.iloc[5,j])/2 
              if raw8.iloc[i,j+2] >Range.iloc[3,j]:
                     raw8.iat[i,j+2] =Range.iloc[3,j]
                     if j ==1:
                            raw8.iat[i,j+2] =(Range.iloc[4,j]+Range.iloc[5,j])/2 
              
raw8 = raw8.round(2)

raw8['Intub'] =0

raw8.to_csv(os.getcwd()+"\\2NonIntubationSubsample.csv", index =0)

raw9 = raw8.drop_duplicates(subset=['ICUSTAY_ID'])
N_nonintub = len(raw9)
print('The number of non_intubated patients is :', N_nonintub)


#%%% trim the number of non-intubated patients to make it two times of intubated patients.

#raw9 = pd.read_csv(os.getcwd()+"\\NonIntubSample.csv")
N_intub = 1537
N_timesteps = 7
row = N_intub*2*N_timesteps

raw10 = raw9.iloc[:row, :]


raw10.to_csv(os.getcwd()+"\\NonIntubSample.csv", index =0)
