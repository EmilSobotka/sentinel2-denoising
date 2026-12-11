import os
import sys
from pathlib import Path

import numpy as np

#band order
BAND_ORDER = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]

#bands SL2P uses (20 m collection "S2_SR")
SL2P_BANDS = ["B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]


class SL2P:
    ALL_VARS = {"lai": "LAI", "fapar": "fAPAR", "fcover": "fCOVER"} #sl2p names

    def __init__(self, sl2pRepo, collection="S2_SR", variables=("lai", "fapar", "fcover")):
        self.VARS = {}
        for variable in variables:
            self.VARS[variable] = self.ALL_VARS[variable]
        self.collection = collection

        repo = str(Path(sl2pRepo).resolve())
        sys.path.insert(0, repo)
        from tools import SL2PV0, dictionariesSL2P, toolsNets

        self.toolsNets = toolsNets
        self.netOptions = dictionariesSL2P.make_net_options()
        self.outputParams = dictionariesSL2P.make_outputParams()
        oldFolder = os.getcwd()
        try:
            os.chdir(repo)
            options = dictionariesSL2P.make_collection_options(SL2PV0)[collection]

            #number of network inputs
            nInputs = 0
            for key in options["Network_Ind"]["features"][0]["properties"]:
                if key != "Feature Index":
                    nInputs += 1

            #one network per variable
            self.nets = []
            for n in range(options["numVariables"]):
                self.nets.append(toolsNets.makeNetVars(options["Collection_SL2P"], nInputs, n))

            domainCodes = []
            for feature in options["sl2pDomain"]["features"]:
                domainCodes.append(feature["properties"]["DomainCode"])
            self.domain = np.sort(np.array(domainCodes))
        finally:
            os.chdir(oldFolder)

    def inputArray(self, X, geom):
        bandIndex = []
        for band in SL2P_BANDS:
            bandIndex.append(BAND_ORDER.index(band))
        reflectance = np.asarray(X, float)[:, bandIndex]  #[N, 8]

        #view zenith, sun zenith, relative azimuth
        cosines = np.cos(np.deg2rad(np.asarray(geom, float)))  #[N, 3]

        inputs = np.concatenate([cosines, reflectance], axis=1)  #[N, 11]
        return inputs.T[:, :, None]

    def runNets(self, nets, slName, inputs):
        #output of networks for one variable array [N]
        options = self.netOptions[slName][self.collection]
        return np.asarray(self.toolsNets.wrapperNNets(nets, options, inputs)).ravel()

    def predict(self, X, geom):
        inputs = self.inputArray(X, geom)
        traits = {}
        uncertainty = {}
        for trait, slName in self.VARS.items():
            traits[trait] = self.runNets(self.nets, slName, inputs)
            #The existing GROUNDED runner expects a second return value.
            uncertainty[trait] = np.full(len(X), np.nan)
        return traits, uncertainty

    def flags(self, X, geom):
        inputs = self.inputArray(X, geom)
        reflectance = inputs[3:, :, 0]  #[8, N] B03 ... B12
        finite = np.isfinite(reflectance).all(0) & np.isfinite(inputs[:3, :, 0]).all(0)

        #one digit per band, together one code per sample
        with np.errstate(invalid="ignore"):
            digits = np.uint8(np.ceil(np.nan_to_num(reflectance) * 10) % 10)
        powers = 10 ** np.arange(reflectance.shape[0])
        code = np.sum(digits * powers[:, None], axis=0)
        inputFlag = np.isin(code, self.domain, invert=True) | ~finite

        outputFlag = {}
        for trait, slName in self.VARS.items():
            estimate = self.runNets(self.nets, slName, inputs)
            limits = self.outputParams[slName]
            tooLow = estimate < limits["outputOffset"]
            tooHigh = estimate > limits["outputMax"]
            outputFlag[trait] = tooLow | tooHigh | ~np.isfinite(estimate)
        return {"input": inputFlag, "output": outputFlag}
