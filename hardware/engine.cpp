#include <Arduino.h>
#include <ArduinoBLE.h>
#include "samples.h"
#pragma GCC optimize("O3")
// Flat arrays keep the BLE representation identical to the Python checkpoint.
constexpr int N=2707, CB=72, W=80, B=2640, V=2656, D=2704;
struct Model {float a[N];};
Model net,grad,m1,m2,staging;
static_assert(sizeof(Model)==sizeof(initial),"model layout");
float x[180],z[160],h[16],p[3];
float act(float v){return v>0?v:.1f*v;}
void forward(const float* raw){
  float mean[3]={};
  for(int i=0;i<40;i++)for(int j=0;j<3;j++)mean[j]+=raw[6*i+3+j];
  for(float &v:mean)v/=40.f;
  memset(x,0,sizeof x);
  for(int i=0;i<40;i++)for(int j=0;j<3;j++){
    int t=(i/2)*9;
    float g=raw[i*6+j]/180.f;
    x[t+j+(g<0?3:0)]+=.5f*fabsf(g);
    x[t+j+6]+=.5f*(raw[6*i+3+j]-mean[j]);
  }
  const float* a=net.a;
  for(int t=0;t<20;t++)for(int k=0;k<8;k++){
    float s=0;
    for(int j=0;j<9;j++)s+=x[t*9+j]*a[8*j+k];
    z[t*8+k]=act(s+a[CB+k]);
  }
  for(int i=0;i<16;i++){
    float s=0;
    for(int k=0;k<160;k++)s+=z[k]*a[W+k*16+i];
    h[i]=act(s+a[B+i]);
  }
  for(int j=0;j<3;j++){
    float s=0;
    for(int i=0;i<16;i++)s+=h[i]*a[V+3*i+j];
    p[j]=s+a[D+j];
  }
  float top=fmaxf(p[0],fmaxf(p[1],p[2])),sum=0;
  for(float &v:p)sum+=(v=expf(v-top));
  for(float &v:p)v/=sum;
}
void backward(int label,float scale){
  float *g=grad.a,*a=net.a,dh[16];
  for(int j=0;j<3;j++){p[j]=(p[j]-float(j==label))*scale;g[D+j]+=p[j];}
  for(int i=0;i<16;i++){
    float s=0;
    for(int j=0;j<3;j++){
      int at=V+3*i+j;
      g[at]+=h[i]*p[j]; s+=a[at]*p[j];
    }
    dh[i]=s*(h[i]>0?1.f:.1f);g[B+i]+=dh[i];
  }
  for(int k=0;k<160;k++){
    float dz=0;
    for(int i=0;i<16;i++){
      int at=W+16*k+i;
      g[at]+=z[k]*dh[i];dz+=a[at]*dh[i];
    }
    if(z[k]<=0)dz*=.1f;
    g[CB+k%8]+=dz;
    for(int j=0;j<9;j++)g[j*8+k%8]+=x[(k/8)*9+j]*dz;
  }
}
void epoch(int r){
  for(int batch=0;batch<64;batch++){
    const auto *idx=orders+(r-1)*2048+batch*32;
    int norm=0;
    for(int j=0;j<32;j++)norm+=scale2[idx[j]];
    memset(&grad,0,sizeof grad);
    for(int j=0;j<32;j++){
      int i=idx[j];
      forward(trainX+6*(ends[i]-39));
      backward(trainY[i],float(scale2[i])/norm);
      if(j%8==7)BLE.poll();
    }
    int t=(r-1)*64+batch+1;
    float b1=1-powf(.9f,t),b2=1-powf(.999f,t);
    for(int i=0;i<N;i++){
      float g=grad.a[i],&m=m1.a[i],&v=m2.a[i];
      m=.9f*m+.1f*g; v=.999f*v+.001f*g*g;
      net.a[i]-=.003f*(m/b1)/(sqrtf(v/b2)+1.e-7f);
    }
    BLE.poll();
  }
}
uint16_t metrics[9];
void score(const float* raw,const uint8_t* y,int n){
  memset(metrics,0,sizeof metrics);
  for(int i=39;i<n;i++){
    forward(raw+6*(i-39));
    int q=0;
    for(int j=1;j<3;j++)if(p[j]>p[q])q=j;
    metrics[y[i]*3+q]++;
    if(i%16==0)BLE.poll();
  }
}
BLEService service("cc37f200-7c00-4e58-a242-1cd56189ee30");
BLECharacteristic inputPacket("cc37f201-7c00-4e58-a242-1cd56189ee30", BLEWrite, 200);
BLECharacteristic outputPacket("cc37f202-7c00-4e58-a242-1cd56189ee30", BLENotify, 200);
const int bytes=sizeof(Model);
uint8_t packet[200];
uint32_t checksum(const void* data) {
  const uint8_t* raw = static_cast<const uint8_t*>(data);
  uint32_t crc = 0xffffffff;
  for (int i = 0; i < bytes; ++i) {
    crc ^= raw[i];
    for (int b = 0; b < 8; ++b)
      crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0u);
  }
  return ~crc;
}

void put32(int offset, uint32_t value) {
  memcpy(packet + offset, &value, 4);
}


int done=0,version=0,received=0;
uint32_t elapsed=0;
void reply(int len){outputPacket.writeValue(packet,len);}
void handlePacket(){
 int len=inputPacket.readValue(packet,sizeof packet);
 if(len<4)return;
 int op=packet[0],r=packet[1],off=packet[2]+256*packet[3];
 if(op=='I'){
   memcpy(&net,initial,bytes);memset(&m1,0,bytes);memset(&m2,0,bytes);
   done=version=received=0;
   put32(4,checksum(&net));put32(8,2048);packet[12]=Participant;packet[13]=40;reply(14);
 }else if(op=='T'&&r==version+1&&r<=16){
   reply(4);
   if(done!=r){uint32_t start=micros();epoch(r);elapsed=micros()-start;done=r;}
 }else if(op=='Q'){
   put32(4,done);put32(8,version);put32(12,checksum(&net));put32(16,elapsed);reply(20);
  }else if(op=='L'&&done==r){
   version=r;put32(4,checksum(&net));reply(8);
 }else if(op=='G'&&off<bytes&&len==5){
   int n=min(int(packet[4]),bytes-off);
   if(n>196)return;
   memcpy(packet+4,((uint8_t*)&net)+off,n);reply(n+4);
 }else if(op=='W'&&off+len-4<=bytes){
   if(off==0)received=0;
   if(off>received)return;
   memcpy(((uint8_t*)&staging)+off,packet+4,len-4);
   received=max(received,off+len-4);reply(4);
 }else if(op=='C'&&len==8){
   uint32_t expected;memcpy(&expected,packet+4,4);
   if(received==bytes&&checksum(&staging)==expected){
     memcpy(&net,&staging,bytes);done=version=r;received=0;
   }
   put32(4,checksum(&net));reply(8);
 }else if(op=='V'||op=='X'||op=='Z'){
   if(op=='V')score(validX,validY,sizeof validY);
   if(op=='X')score(testX,testY,sizeof testY);
   if(op=='Z')score(unseenX,unseenY,sizeof unseenY);
   memcpy(packet+4,metrics,sizeof metrics);reply(22);
 }
}
void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  if (!BLE.begin()) {
    while (true) {
      digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
      delay(150);
    }
  }
  memcpy(&net,initial,bytes);
  BLE.setConnectionInterval(8, 16);
  BLE.setDeviceName(DeviceName);
  BLE.setLocalName(DeviceName);
  BLEAdvertisingData adv;
  adv.setFlags(0x06);
  adv.setLocalName(DeviceName);
  adv.setAdvertisedServiceUuid(service.uuid());
  BLE.setAdvertisingData(adv);
  BLE.setAdvertisingInterval(80);
  service.addCharacteristic(inputPacket);
  service.addCharacteristic(outputPacket);
  BLE.addService(service);
  BLE.advertise();
}

void loop() {
  BLEDevice peer = BLE.central();
  if (!peer) return;
  digitalWrite(LED_BUILTIN, HIGH);
  while (peer.connected()) {
    BLE.poll();
    if (inputPacket.written()) handlePacket();
  }
  digitalWrite(LED_BUILTIN, LOW);
}
