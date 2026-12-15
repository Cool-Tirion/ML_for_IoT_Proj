#include <Arduino_LSM9DS1.h>
bool ready;
char tag='P';
uint32_t due, lastRead, segment=0;
void setup(){
  Serial.begin(115200);
  ready=IMU.begin();
  due=lastRead=millis();
}
void loop(){
  if(!Serial){tag='P'; due=lastRead=millis(); delay(5); return;}
  if(!ready){Serial.println("ERR,IMU"); delay(500); return;}
  while(Serial.available()){
    char c=Serial.read();
    if(c=='P'||c=='A'||c=='D'||c=='N'){
      if(tag=='P' && c!='P') ++segment;
      tag=c;
    }
  }
  uint32_t now=millis();
  if((int32_t)(now-due)<0) return;
  if(now-lastRead>1000){Serial.println("ERR,IMU");lastRead=now;}
  if(!IMU.accelerationAvailable()||!IMU.gyroscopeAvailable()) return;
  float v[6];
  if(!IMU.readAcceleration(v[0],v[1],v[2])||!IMU.readGyroscope(v[3],v[4],v[5])) return;
  due=(now-due>=20 ? now : due)+20;
  lastRead=now;
  Serial.print("IMU,"); Serial.print(now); Serial.print(',');
  Serial.print(segment); Serial.print(','); Serial.print(tag);
  for(float x:v){Serial.print(','); Serial.print(x,5);}
  Serial.println();
}

