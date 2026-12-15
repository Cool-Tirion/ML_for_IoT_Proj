#include <Arduino.h>
#include <Arduino_LSM9DS1.h>
#include "weights.h"
// Board inference at 50 Hz. Each prediction uses 40 samples with a 5-sample hop.

float p[3];
void forward(const float* g){
 float h[16];memcpy(h,b,sizeof h);
 for(int t=0;t<20;t++)for(int k=0;k<8;k++){
   float z=cb[k];
   for(int j=0;j<9;j++) z+=0.5f*(g[18*t+j]+g[18*t+j+9])*C[j*8+k];
   z=fmaxf(z,.1f*z);
   for(int i=0;i<16;i++) h[i]+=z*W[(t*8+k)*16+i];
 }
 memcpy(p,bias,sizeof p);
 for(int i=0;i<16;i++) for(int j=0;j<3;j++)
   p[j]+=fmaxf(h[i],.1f*h[i])*V[i*3+j];
 float top=fmaxf(p[0],fmaxf(p[1],p[2])),s=0;
 for(float &v:p)s+=(v=expf(v-top));
 for(float &v:p)v/=s;
}
float windowG[360];
int filled=0;
bool ready;
uint32_t due,lastRead;
void clearHistory(){filled=0;}
void setup(){
 Serial.begin(115200);
 ready=IMU.begin();due=lastRead=millis();
}
void loop(){
 if(!Serial){clearHistory();due=lastRead=millis();delay(5);return;}
 uint32_t now=millis();
 if(!ready||now-lastRead>1000){Serial.println("ERR,IMU");delay(200);lastRead=millis();due=lastRead;clearHistory();return;}
 if((int32_t)(now-due)<0)return;
 if(now-lastRead>35){clearHistory();due=now;}
 if(!IMU.gyroscopeAvailable()||!IMU.accelerationAvailable())return;
 float g[3];if(!IMU.readGyroscope(g[0],g[1],g[2]))return;
 lastRead=now;due=(now-due>=20?now:due)+20;
 float a[3];if(!IMU.readAcceleration(a[0],a[1],a[2]))return;
 float* x=windowG+filled*9;
 for(int i=0;i<3;i++){
   x[i]=fmaxf(g[i]/180.f,0.f);
   x[i+3]=fmaxf(-g[i]/180.f,0.f);
   x[i+6]=a[i];
 }
 if(++filled<40)return;
 // Center a separate buffer so overlapping windows always start with raw readings.
 static float centered[360];
 memcpy(centered,windowG,sizeof centered);
 for(int j=6;j<9;j++){
   float sum=0;
   for(int i=0;i<40;i++)sum+=windowG[9*i+j];
   for(int i=0;i<40;i++)centered[9*i+j]-=sum/40.f;
 }
 forward(centered);
 memmove(windowG,windowG+45,315*sizeof(float));filled=35;
 int q=0;for(int j=1;j<3;j++)if(p[j]>p[q])q=j;
 const char* labels[]={"LEFT","RIGHT","NONE"};
 Serial.print("PRED,");Serial.print(now);Serial.print(',');Serial.print(labels[q]);
 for(float v:p){Serial.print(',');Serial.print(v,6);}
 Serial.println(",GESTURE");
}
