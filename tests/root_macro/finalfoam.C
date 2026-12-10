// Builds a real ROOT TFoam, makes events and finalizes it, printing what ROOT
// itself prints on the way - Initialize's banners, Finalize's report and the
// weight monitor's histograms - and then the numbers behind them exactly, for
// PyFoam to match. The density is a product of coordinates only: no libm
// call, nothing a compiler can fuse, so the numbers are the same bits in C++
// and in NumPy.
#include "TFoam.h"
#include "TFoamIntegrand.h"
#include "TRandom3.h"
#include <cstdio>
#include <iostream>

class ProdDistr : public TFoamIntegrand {
public:
   Double_t Density(Int_t /*ndim*/, Double_t *x) override
   {
      return x[0] * x[0] * x[1];
   }
};

void finalfoam(int seed = 4357, int rejection = 1)
{
   auto *foam = new TFoam("FoamX");
   foam->SetkDim(2);
   foam->SetnCells(200);
   foam->SetOptRej(rejection);
   foam->SetChat(1);
   foam->SetRho(new ProdDistr());
   foam->SetPseRan(new TRandom3(seed));
   foam->Initialize();
   for (int i = 0; i < 2000; i++)
      foam->MakeEvent();
   Double_t norm = 0.0, errel = 0.0, result = 0.0, error = 0.0;
   Double_t average = 0.0, limit = 0.0, sigma = 0.0;
   foam->Finalize(norm, errel);
   foam->GetIntegMC(result, error);
   foam->GetWtParams(0.0005, average, limit, sigma);
   std::cout.flush();
   printf("norm %.17g %.17g\n", norm, errel);
   printf("integmc %.17g %.17g\n", result, error);
   printf("wtparams %.17g %.17g %.17g\n", average, limit, sigma);
}
