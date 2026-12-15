// Numericitems projection. Retain only selected IDs and bounded pre-landmark times.
// Quoted commas and doubled quotes within fields are supported. Numeric records
// have CRLF separators. Reject malformed records, then check total record count.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
static long long lower[100000],upper[100000];
static int allow[100000], keep[100000];
int main(int argc, char **argv) {
 FILE* f=fopen(argv[1],"r");int i; long long a,b;
 if(!f)return 1;
 while(fscanf(f,"%d %lld %lld",&i,&a,&b)==3) {if (i<0||i>=100000)return 2;allow[i]=1;lower[i]=a;upper[i]=b;}
 fclose(f); f=fopen(argv[2],"r");if(!f)return 2;
 while(fscanf(f,"%d",&i)==1)keep[i]=1;
 fclose(f);
 char *s=NULL; size_t n=0;long long total=0,candidate=0,malformed=0,kept=0;
 if(getline(&s,&n,stdin)<0||strncmp(s,"admissionid,itemid",18))return 3;
 puts("stay_id,itemid,x,unit,t,s,updated");
 while(getline(&s,&n,stdin)>0) {
   total++;char *p=s;
   if(*p<'0'||*p>'9') {malformed++;continue;}
   int k=0;
   while(*p>='0'&&*p<='9')k=10*k+*p++-'0';
   if (*p++!=','||k>=100000||k<0){malformed++;continue;}
   if (!allow[k])continue;
   int item=0;while(*p>='0'&&*p<='9')item=10*item+*p++-'0';
   if (*p++!=','||item>=100000||item<0){malformed++;continue;}
   if (!keep[item])continue;
   candidate++;
   char* fields[16];int j=2,quoted=0;
   fields[2]=p;
   for(;*p;p++) {
     if (*p=='"')quoted=!quoted;
     else if(*p==','&&!quoted) {if(j>=15)break;*p=0;fields[++j]=p+1;}
   }
   if (quoted||j!=14){malformed++;continue;}
   char* end;
   long long t=strtoll(fields[8],&end,10);
   if (*end||end==fields[8]||t<lower[k]||t>=upper[k])continue;
   long long u=strtoll(fields[9],&end,10);
   if (*end||end==fields[9]||u<lower[k]||u>=upper[k])continue;
   printf("%d,%d,%s,%s,%lld,%lld,%s\n",k,item,fields[4],fields[6],t,u,fields[11]);kept++;
 }
 fprintf(stderr,"records %lld candidates %lld malformed %lld kept %lld\n",total,candidate,malformed,kept);
 return ferror(stdin)||fflush(stdout)||malformed?9:0;
}
