require 'torch'
require 'optim'

local tester = torch.Tester()
local tests = torch.TestSuite()
local S = optim.lr_scheduler

local function rates(scheduler, config, n)
   local list = {}
   for i = 1, n do
      scheduler:step()
      list[i] = config.learningRate
   end
   return list
end

local function check(got, expected, name)
   for i = 1, #expected do
      tester:assertalmosteq(got[i], expected[i], 1e-12, name .. ', epoch ' .. (i - 1))
   end
end

function tests.StepLR()
   local config = {learningRate = 0.5}
   check(rates(S.StepLR(config, 3, 0.1), config, 8), {0.5, 0.5, 0.5, 0.05, 0.05, 0.05, 0.005, 0.005}, 'StepLR')
   config = {learningRate = 1}
   local s = S.StepLR(config, 2)
   tester:assertalmosteq(s:step(5), 0.01, 1e-15, 'step(epoch)')
   tester:assertalmosteq(s:step(), 0.001, 1e-15, 'step after step(epoch)')
end

function tests.MultiStepLR()
   local config = {learningRate = 1}
   check(rates(S.MultiStepLR(config, {2, 5}, 0.5), config, 7), {1, 1, 0.5, 0.5, 0.5, 0.25, 0.25}, 'MultiStepLR')
   tester:assertError(function() S.MultiStepLR({learningRate = 1}, {5, 2}) end, 'milestones not increasing')
end

function tests.ExponentialLR()
   local config = {learningRate = 2}
   check(rates(S.ExponentialLR(config, 0.5), config, 4), {2, 1, 0.5, 0.25}, 'ExponentialLR')
end

function tests.LambdaLR()
   local config = {learningRate = 2}
   check(rates(S.LambdaLR(config, function(epoch) return 1 / (1 + epoch) end), config, 4), {2, 1, 2 / 3, 0.5}, 'LambdaLR')
end

function tests.CosineAnnealingLR()
   local config = {learningRate = 1}
   check(rates(S.CosineAnnealingLR(config, 4, 0.2), config, 5), {1, 0.2 + 0.8 * (1 + math.cos(math.pi / 4)) / 2, 0.6,
      0.2 + 0.8 * (1 + math.cos(3 * math.pi / 4)) / 2, 0.2}, 'CosineAnnealingLR')
end

function tests.ReduceLROnPlateau()
   local config = {learningRate = 1}
   local s = S.ReduceLROnPlateau(config, {patience = 2, factor = 0.5})
   local got = {}
   for i, loss in ipairs{10, 9, 9, 9, 9, 9, 9, 9, 5, 5} do
      got[i] = s:step(loss)
   end
   -- epochs 2, 3, 4 do not improve on 9: reduced at the third; then again three epochs later
   check(got, {1, 1, 1, 1, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25}, 'ReduceLROnPlateau')

   config = {learningRate = 1}
   s = S.ReduceLROnPlateau(config, {mode = 'max', patience = 0, factor = 0.1, minLR = 0.05, cooldown = 1})
   got = {}
   for i, accuracy in ipairs{0.5, 0.4, 0.4, 0.4, 0.4, 0.4} do
      got[i] = s:step(accuracy)
   end
   -- reduced at once, one epoch of cooldown, reduced again but not below minLR
   check(got, {1, 0.1, 0.1, 0.05, 0.05, 0.05}, 'ReduceLROnPlateau max, cooldown, minLR')

   -- a relative threshold: 1% better does not count with threshold 0.05
   config = {learningRate = 1}
   s = S.ReduceLROnPlateau(config, {patience = 0, threshold = 0.05})
   s:step(100)
   tester:asserteq(s:step(99), 0.1, 'a small improvement does not count')
   config = {learningRate = 1}
   s = S.ReduceLROnPlateau(config, {patience = 0, threshold = 0.5, thresholdMode = 'abs'})
   s:step(100)
   tester:asserteq(s:step(99), 1, 'absolute threshold')
   tester:assertError(function() S.ReduceLROnPlateau({learningRate = 1}, {factor = 1}) end, 'factor 1')
end

function tests.WithSGD()
   -- the scheduler drives the rate that optim.sgd uses
   local config = {learningRate = 1}
   local scheduler = S.StepLR(config, 1, 0.5)
   local x = torch.Tensor{0}
   local function feval() return 0, torch.Tensor{1} end
   for epoch = 1, 3 do
      scheduler:step()
      optim.sgd(feval, x, config)
   end
   tester:assertalmosteq(x[1], -1.75, 1e-12, 'sgd steps of 1, 0.5 and 0.25')
end

function tests.AdamAMSGrad()
   -- one parameter with gradients 1, then 0.1: plain Adam's second moment falls, AMSGrad keeps the maximum
   local grads = {1, 0.1, 0.1, 0.1}
   local function run(amsgrad)
      local k = 0
      local function feval() k = k + 1; return 0, torch.Tensor{grads[k]} end
      local x, state = torch.Tensor{0}, {}
      local config = {learningRate = 0.1, beta1 = 0.9, beta2 = 0.5, amsgrad = amsgrad}
      for i = 1, #grads do optim.adam(feval, x, config, state) end
      return x[1], state
   end
   -- by hand
   local m, v, vmax, x, xams = 0, 0, 0, 0, 0
   for t, g in ipairs(grads) do
      m = 0.9 * m + 0.1 * g
      v = 0.5 * v + 0.5 * g * g
      vmax = math.max(vmax, v)
      local step = 0.1 * math.sqrt(1 - 0.5 ^ t) / (1 - 0.9 ^ t)
      x = x - step * m / (math.sqrt(v) + 1e-8)
      xams = xams - step * m / (math.sqrt(vmax) + 1e-8)
   end
   local plain = run(false)
   local ams, state = run(true)
   tester:assertalmosteq(plain, x, 1e-12, 'adam')
   tester:assertalmosteq(ams, xams, 1e-12, 'adam with amsgrad')
   tester:assert(math.abs(ams) < math.abs(plain), 'amsgrad takes smaller steps after a large gradient')
   tester:assertalmosteq(state.maxV[1], 0.5, 1e-12, 'the maximum of the second moment is kept')
end

function tests.Fixes()
   -- sgd: weightDecay and weightDecays together
   tester:assertError(function()
      optim.sgd(function() return 0, torch.Tensor{1} end, torch.Tensor{0}, {weightDecay = 0.1, weightDecays = torch.Tensor{0.1}})
   end, 'weightDecay with weightDecays')
   -- lbfgs does not write the global r
   rawset(_G, 'r', nil)
   local function quadratic(x) return x:dot(x), x * 2 end
   optim.lbfgs(quadratic, torch.Tensor{3, -2, 1}, {maxIter = 5})
   tester:assert(rawget(_G, 'r') == nil, 'lbfgs leaves no global')
   -- cg still minimises
   local x = optim.cg(quadratic, torch.Tensor{3, -2, 1}, {maxIter = 20})
   tester:assertlt(x:norm(), 1e-6, 'cg minimises a quadratic')
end

tester:add(tests)
tester:run()
if tester.errors and #tester.errors > 0 then os.exit(1) end
