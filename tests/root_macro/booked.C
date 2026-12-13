// Writes three foams whose histograms are ROOT's answers in tests/data/booked-6.40.json: one cut by
// Carver, and two by Varedu, of which the last has made no event.
#include "TFile.h"
#include "TFoam.h"
#include "TRandom3.h"
#include "TMath.h"
Double_t Slope(Int_t, Double_t *x) { return x[0] * x[0] * x[1]; }
// The squares are statements of their own, so that no compiler fuses them into the sum.
Double_t Peak(Int_t, Double_t *x)
{
   Double_t a = (x[0] - 0.3) / 0.2, b = (x[1] - 0.6) / 0.1;
   Double_t a2 = a * a;
   Double_t b2 = b * b;
   return 1 / (1 + a2 + b2);
}
void one(const char *name, Int_t drive, Double_t (*rho)(Int_t, Double_t *), Int_t cells, Int_t events)
{
   TRandom3 random(4357);
   TFoam foam(name); foam.SetkDim(2); foam.SetnCells(cells); foam.SetnSampl(60); foam.SetOptDrive(drive); foam.SetChat(0);
   foam.SetRhoInt((Double_t (*)(Int_t, Double_t *))rho); foam.SetPseRan(&random); foam.Initialize();
   for (Int_t i = 0; i < events; ++i) foam.MakeEvent();
   foam.Write(name);
}
void booked() { TFile file("booked.root", "RECREATE"); one("Carved", 2, Peak, 20, 30); one("Varied", 1, Peak, 20, 30); one("Sloped", 1, Slope, 8, 0); file.Close(); }
