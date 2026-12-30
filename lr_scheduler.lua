--[[
   Learning rate schedulers (torch.optim.lr_scheduler of PyTorch).

   A scheduler changes the learningRate field of the config table that is given to an
   optimiser such as optim.sgd or optim.adam:

      local config = {learningRate = 0.1, momentum = 0.9}
      local scheduler = optim.lr_scheduler.StepLR(config, 30, 0.1)
      for epoch = 1, 100 do
         scheduler:step()
         -- train one epoch with optim.sgd(feval, x, config)
      end

   As in PyTorch v0.4.0, step() is called at the start of each epoch. Epochs count from 0:
   the first call sets the rate of epoch 0, which is the initial rate.
   step(epoch) sets the rate of the given epoch.

   Note that some optimisers have a learningRateDecay of their own, which is applied on top.
--]]

optim.lr_scheduler = {}
local lr_scheduler = optim.lr_scheduler

local Scheduler = {}
Scheduler.__index = Scheduler

local function new(class, config, lastEpoch)
   assert(type(config) == 'table', 'the first argument must be the config table of the optimiser')
   assert(type(config.learningRate) == 'number', 'config.learningRate must be set')
   local self = setmetatable({}, class)
   self.config = config
   self.baseLR = config.learningRate
   self.lastEpoch = lastEpoch or -1
   return self
end

function Scheduler:step(epoch)
   if epoch == nil then
      epoch = self.lastEpoch + 1
   end
   self.lastEpoch = epoch
   self.config.learningRate = self:getLR()
   return self.config.learningRate
end

local function subclass()
   local class = setmetatable({}, {__index = Scheduler})
   class.__index = class
   return class
end

-- LambdaLR(config, f): the initial rate times f(epoch).
local LambdaLR = subclass()
function lr_scheduler.LambdaLR(config, f, lastEpoch)
   assert(type(f) == 'function', 'the second argument must be a function of the epoch')
   local self = new(LambdaLR, config, lastEpoch)
   self.f = f
   return self
end
function LambdaLR:getLR()
   return self.baseLR * self.f(self.lastEpoch)
end

-- StepLR(config, stepSize [, gamma]): multiplies the rate by gamma (default 0.1) every stepSize epochs.
local StepLR = subclass()
function lr_scheduler.StepLR(config, stepSize, gamma, lastEpoch)
   assert(type(stepSize) == 'number' and stepSize >= 1, 'stepSize must be a number of epochs')
   local self = new(StepLR, config, lastEpoch)
   self.stepSize = stepSize
   self.gamma = gamma or 0.1
   return self
end
function StepLR:getLR()
   return self.baseLR * self.gamma ^ math.floor(self.lastEpoch / self.stepSize)
end

-- MultiStepLR(config, milestones [, gamma]): multiplies the rate by gamma (default 0.1) at each of
-- the epochs in the increasing list milestones.
local MultiStepLR = subclass()
function lr_scheduler.MultiStepLR(config, milestones, gamma, lastEpoch)
   assert(type(milestones) == 'table', 'milestones must be a list of epochs')
   for i = 2, #milestones do
      assert(milestones[i] > milestones[i - 1], 'milestones must be increasing')
   end
   local self = new(MultiStepLR, config, lastEpoch)
   self.milestones = milestones
   self.gamma = gamma or 0.1
   return self
end
function MultiStepLR:getLR()
   local passed = 0
   for _, milestone in ipairs(self.milestones) do
      if milestone <= self.lastEpoch then
         passed = passed + 1
      end
   end
   return self.baseLR * self.gamma ^ passed
end

-- ExponentialLR(config, gamma): multiplies the rate by gamma every epoch.
local ExponentialLR = subclass()
function lr_scheduler.ExponentialLR(config, gamma, lastEpoch)
   assert(type(gamma) == 'number', 'gamma must be a number')
   local self = new(ExponentialLR, config, lastEpoch)
   self.gamma = gamma
   return self
end
function ExponentialLR:getLR()
   return self.baseLR * self.gamma ^ self.lastEpoch
end

-- CosineAnnealingLR(config, tMax [, etaMin]): follows half a cosine from the initial rate down to
-- etaMin (default 0) at epoch tMax.
local CosineAnnealingLR = subclass()
function lr_scheduler.CosineAnnealingLR(config, tMax, etaMin, lastEpoch)
   assert(type(tMax) == 'number' and tMax > 0, 'tMax must be a number of epochs')
   local self = new(CosineAnnealingLR, config, lastEpoch)
   self.tMax = tMax
   self.etaMin = etaMin or 0
   return self
end
function CosineAnnealingLR:getLR()
   return self.etaMin + (self.baseLR - self.etaMin) * (1 + math.cos(math.pi * self.lastEpoch / self.tMax)) / 2
end

-- ReduceLROnPlateau(config [, options]): multiplies the rate by factor when a measured value has
-- stopped improving. Call step(value) after each epoch, for example with the validation loss.
-- options:
--   mode          'min' (default): lower is better; 'max': higher is better
--   factor        0.1
--   patience      10: epochs without improvement that are accepted before the rate is reduced
--   threshold     1e-4: the least change that counts as an improvement
--   thresholdMode 'rel' (default): relative to the best value; 'abs': absolute
--   cooldown      0: epochs to wait after a reduction before counting again
--   minLR         0
--   eps           1e-8: a reduction smaller than this is not applied
--   verbose       false
local ReduceLROnPlateau = {}
ReduceLROnPlateau.__index = ReduceLROnPlateau
function lr_scheduler.ReduceLROnPlateau(config, options)
   assert(type(config) == 'table', 'the first argument must be the config table of the optimiser')
   assert(type(config.learningRate) == 'number', 'config.learningRate must be set')
   options = options or {}
   local self = setmetatable({}, ReduceLROnPlateau)
   self.config = config
   self.mode = options.mode or 'min'
   self.factor = options.factor or 0.1
   self.patience = options.patience or 10
   self.threshold = options.threshold or 1e-4
   self.thresholdMode = options.thresholdMode or 'rel'
   self.cooldown = options.cooldown or 0
   self.minLR = options.minLR or 0
   self.eps = options.eps or 1e-8
   self.verbose = options.verbose or false
   assert(self.factor < 1, 'factor must be less than 1')
   assert(self.mode == 'min' or self.mode == 'max', "mode must be 'min' or 'max'")
   assert(self.thresholdMode == 'rel' or self.thresholdMode == 'abs', "thresholdMode must be 'rel' or 'abs'")
   self.best = self.mode == 'min' and math.huge or -math.huge
   self.cooldownCounter = 0
   self.numBadEpochs = 0
   self.lastEpoch = -1
   return self
end

function ReduceLROnPlateau:isBetter(value)
   local best, threshold = self.best, self.threshold
   if self.mode == 'min' then
      if self.thresholdMode == 'rel' then
         return value < best * (1 - threshold)
      end
      return value < best - threshold
   end
   if self.thresholdMode == 'rel' then
      return value > best * (1 + threshold)
   end
   return value > best + threshold
end

function ReduceLROnPlateau:step(value, epoch)
   assert(type(value) == 'number', 'step needs the measured value')
   if epoch == nil then
      epoch = self.lastEpoch + 1
   end
   self.lastEpoch = epoch
   if self:isBetter(value) then
      self.best = value
      self.numBadEpochs = 0
   else
      self.numBadEpochs = self.numBadEpochs + 1
   end
   if self.cooldownCounter > 0 then
      self.cooldownCounter = self.cooldownCounter - 1
      self.numBadEpochs = 0 -- bad epochs during the cooldown do not count
   end
   if self.numBadEpochs > self.patience then
      local old = self.config.learningRate
      local new = math.max(old * self.factor, self.minLR)
      if old - new > self.eps then
         self.config.learningRate = new
         if self.verbose then
            print(string.format('Epoch %5d: reducing learning rate to %.4e.', epoch, new))
         end
      end
      self.cooldownCounter = self.cooldown
      self.numBadEpochs = 0
   end
   return self.config.learningRate
end
