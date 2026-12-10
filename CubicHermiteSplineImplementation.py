import numpy as np
import math
from itertools import combinations_with_replacement
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from iteratedFunctionInterpolation import cubic_spline

# The logistic map equation and it's inverses

def logisticMap(x,r=3.6):
    return r*(x-x*x)

def logisitcMapInversePos(x,r=3.6):
    return (1+math.sqrt(1-(4*x)/r))/2

def logisitcMapInverseNeg(x,r=3.6):
    return (1-math.sqrt(1-(4*x)/r))/2


def iterateFunction(i, fx, n):
    """
    f plugged into itself n times.

    :param i:
    :param fx:
    :param n:
    :return:
    """
    output = i
    for _ in range(n):
        output = fx(output)

    return output

def generateCriticalPoints(x,length,posfunc,negfunc,filterOutCloseValues=False, diffthreshold = 1e-8, sizethreshold = 1e-5):
    """
    The critical points of the logistic map equation can be found by computing
    different combinations of either the positive of negative inverse on 1/2.
    This function implements that.

    :param x: the value it has to equal, in the case of the logistic map equation this is always 1/2
    :param length: N-1 iterations of the function.
    :param posfunc: the positive version of the inverse
    :param negfunc: the negative version of the inverse
    :return:
    """

    #Initialize the symbols for the combinations with replacement function
    a = "NP"

    #Initialize the critical points array.
    criticalPoints = [x]
    if length == 0:
        return criticalPoints


    for l in range(1,length+1):

        #Get the possible combinations for each length.
        allpossiblecombs = list(combinations_with_replacement(a,l))
        for i in range(len(allpossiblecombs)):

            # Set the active value to the value fed into the function
            activeValue = x
            for k in range(len(allpossiblecombs[i])):

                #Apply the negative or positive inverse on the active value
                try:
                    if allpossiblecombs[i][k] == "P":
                        activeValue = posfunc(activeValue)
                    elif allpossiblecombs[i][k] == "N":
                        activeValue = negfunc(activeValue)
                except:

                    #If it's complex or throws an error discard that inital point.
                    continue

            criticalPoints.append(activeValue)

    #Remove duplicates.
    criticalPoints = list(set(criticalPoints))

    #Sort greatest to least.
    criticalPoints.sort()

    #Filter out critical points that are too close in the diff threshold.
    if filterOutCloseValues:
        for i in range(1,len(criticalPoints)):
            if abs(criticalPoints[i-1]-criticalPoints[i]) < diffthreshold:
                criticalPoints[i-1] = -1 #Set value to be removed.
        criticalPoints = [item for item in criticalPoints if item != -1] #Remove values that are too close.

    return criticalPoints

def getInBetweenPoints(x:list,repeat=1):
    """
    Given a list of points return a list of the points inbetween it alongside the original points.

    :param x: input list of critical points
    :param repeat: number of times to repeat finding the midpoints
    :return: an array with the midpoints and the previous array
    """
    oldarray = x.copy()
    for _ in range(repeat):
        midpoints = []
        for i in range(1,len(oldarray)):
            midpoints.append((oldarray[i-1]+oldarray[i])*.5)

        oldarray.extend(midpoints)
        oldarray.sort()

    return oldarray

def generateDomain(length, threshold=1e-8):

    #Generate a list of the critical points of the logistic map function
    critpoints = generateCriticalPoints(.5,length,logisitcMapInversePos,logisitcMapInverseNeg)

    #Get the midpoints of the critical points.
    points = getInBetweenPoints(critpoints,repeat=6)

    #Add extra detail for interpolation stability
    extradetail = list(map(lambda x: float(x), list(np.linspace(0,1,8*len(points)))))

    points.extend(extradetail)

    #sort least to greatest.
    points.sort()

    #If points are too close together filter them out.
    for i in range(1, len(points)):
        if abs(points[i - 1] - points[i]) < threshold:
            points[i - 1] = -1

    points = [item for item in points if item != -1]

    return points

def fn_and_deriv(x, n, r=3.6):
    """
    return the logistic map x and the derivative at x

    :param x: Initial point
    :param n: Number of iterations
    :param r: parameter R
    :return: return the f(x) and f'(x)
    """
    y, d = x, 1.0
    for _ in range(n):
        d *= r - 2*r*y      # f'(y) = r(1 - 2y)
        y = r * y * (1 - y)

    return y, d

def build_interp(nodes, n, r=3.6):
    """
    Create a cubic hermite spline at a set of nodes.

    :param nodes: Input node locations
    :param n: number of iterations of the logistic map function
    :param r: parameter R
    :return: a cubic hermite spline
    """

    nodes = np.unique(np.asarray(nodes))
    vals, ders = zip(*(fn_and_deriv(x, n, r) for x in nodes))

    return CubicHermiteSpline(nodes, vals, ders)

def build_cubic(nodes, n, r=3.6):
    """
    Create a cubic hermite spline at a set of nodes.

    :param nodes: Input node locations
    :param n: number of iterations of the logistic map function
    :param r: parameter R
    :return: a cubic hermite spline
    """

    nodes = np.unique(np.asarray(nodes))
    vals, ders = zip(*(fn_and_deriv(x, n, r) for x in nodes))

    return CubicSpline(nodes, vals)


if __name__ == "__main__":

    #Number of iterations.
    iters = 500

    #Generate the domain
    criticalPoints = generateCriticalPoints(.5,iters-1,logisitcMapInversePos,logisitcMapInverseNeg)

    domain = generateDomain(iters - 1) #Generate the node locations

    #Build the cubic hermitc spline
    spl = build_interp(domain, iters)

    accuracies = []


    #Check initial points from .01 to .99
    for n in range(1,100):

        initialValue = n/100

        #Iterate the initial value normally
        scrambledNumber = iterateFunction(initialValue, logisticMap, iters)

        #Which roots coorespond to the scrambled number on the interpolation
        roots = spl.solve(scrambledNumber, extrapolate=False)

        #Which root is closest to the initial point
        rootsAcc = list(map(lambda x: abs(x - initialValue), roots))
        minAcc = min(rootsAcc)
        accuracies.append(minAcc)

        #What is the best guess the interpolation roots gave?
        rootsGuess = roots[rootsAcc.index(minAcc)]

        print(f"Found {rootsGuess} that is within {minAcc}\n of initial point {initialValue}.")


    #What is the max accuracy this interpolation is valid under?
    print(f"After 99 tries, the maximum distance from the initial point is:\n {max(accuracies)}\n at {iters} iterations.")
