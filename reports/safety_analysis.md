# Safety-Critical Analysis Gray Mobility Vitals System.

## 1.Most Dangerous Failure Mode

False negative during gradual is the most dangerous mode of failure. 
deterioration. In cases where the SpO2 of the patient decreases by 0.3 per minute below 
After 20 minutes, every person who reads out seems almost normal. The 
Isolation Forest, which is trained on normal data which are stable, might not mark these. 
until the SpO2 measures 88% - and then brain hypoxia can 
already be occurring.

This is more hazardous than the false alarms since the paramedic 
gets no signal to act at an early stage. An alert of a missed cardiac arrest. 
when subjected to transport might also be deadly in minutes. Unlike a false alarm 
which takes 10 seconds to check, an alarm about a deteriorating 
patient is not recovering at all - the time to act is over quietly.

## 2.Eliminating False Alerts without Lost Degradation.

In this system, three strategies are employed:

**Consecutive window suppression**- An alarm message is issued after 3 consecutive windows have been suppressed. 
Time series anomaly windows (~90 seconds). This reduces transient 
road bumps or short sensor noise are a few examples of artifact alerts.

**Vital-specific bypass** - SpO2 below 88% bypasses the suppression 
rule entirely. Oxygen deprivation is too time-critical to delay by 
90 seconds. This ensures the suppression logic never silences a 
genuine hypoxia alert.

**Trend-based override** - In case of any vital that is regularly worsening. 
trend over x 5 windows, a notification goes off irrespective of the absolute value. 
This picks up the gradual cases of deterioration that the Isolation Forest. 
fails due to individual readings remaining close to normal cluster.

The main idea is asymmetric tolerance the more false we tolerate. 
warnings as opposed to actual deterioration.
# 3.What Should never be automatized in Medical AI.

**Decisions on treatment** - Drug dosage, time of defibrillation and 
implicit paramedic confirmation should always be demanded in airway management. 
The AI score is advisory only.

**Triage override** - A paramedic can see things the sensors cannot: 
patient skin colour, responsiveness, pain response, and medical 
history. The human must always be able to override the AI triage level.

**Do Not Resuscitate Decisions** - These are legal, ethical and 
deeply personal. This is something that should never be made or imposed by any algorithm. 
decision.

**Hospital handover**- Communication between ambulance crew and 
receiving hospital must remain human-to-human. AI summaries can 
assist but cannot replace clinical handover.

The role of this system is to reduce cognitive load on paramedics 
during high-stress transport, not to replace their judgment. In 
safety-critical systems the human remains the final line of defence. 
An AI that acts autonomously in a medical emergency without human 
confirmation is more dangerous than no AI at all.