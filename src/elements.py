import numpy as np
import re
from .matrix_formation import *
from .utilities import *

class ThickLens:
    def __init__(self, R1, R2, d, n):
        '''
        R1 : float - Radius of curvature of the first surface (positive if center to the right)
        R2 : float - Radius of curvature of the second surface (positive if center to the right)
        d : float - Thickness of the lens
        n : float - Refractive index of the lens material for lambda = 550 nm
        '''
        self.R1 = R1
        self.R2 = R2
        self.d = d
        self.n = n
    def matrix(self):           # Calculate the transfer matrix for a thick lens using the provided parameters
        return thick_lens_transfer_matrix(self.R1, self.R2, self.d, self.n)
    def focal_length(self):     # Calculate the focal length of the thick lens using the transfer matrix
        return 1 / (-self.matrix()[1,0])

class ThinLens:
    def __init__(self, f):
        '''
        f : float - Focal length of the lens
        '''
        self.f = f
    def matrix(self):       # Calculate the transfer matrix for a thin lens using the provided focal length
        return thin_lens_transfer_matrix(self.f)

class Mirror:
    def __init__(self, R):
        '''
        R : float - Radius of curvature (positive if center to the right)
        '''
        self.R = R
    def matrix(self):       # Calculate the reflection matrix for a spherical mirror using the provided radius of curvature
        return reflection_matrix(self.R)
    
class Doublet:
    def __init__(self, R1, R2, R3, d1, d2, n1, n2):
        '''
        R1 : float - Radius of curvature of the first surface (positive if center to the right)
        R2 : float - Radius of curvature of the second surface (positive if center to the right)
        R3 : float - Radius of curvature of the third surface (positive if center to the right)
        d1 : float - Thickness of the first lens
        d2 : float - Thickness of the second lens
        n1 : float - Refractive index of the first lens material
        n2 : float - Refractive index of the second lens material
        '''
        self.R1 = R1
        self.R2 = R2
        self.R3 = R3
        self.d1 = d1
        self.d2 = d2
        self.n1 = n1
        self.n2 = n2
    def matrix(self):        # Calculate the transfer matrix for the doublet using the provided parameters
        return doublet_matrix(1, self.n1, self.n2, self.R1, self.R2, self.R3, self.d1, self.d2)
    def focal_length(self):  # Calculate the focal length of the doublet using the transfer matrix
        return 1 / (-self.matrix()[1,0])
    
class Triplet:
    def __init__(self, R1, R2, R3, R4, d1, d2, d3, n1, n2, n3):
        '''
        R1 : float - Radius of curvature of the first surface (positive if center to the right)
        R2 : float - Radius of curvature of the second surface (positive if center to the right)
        R3 : float - Radius of curvature of the third surface (positive if center to the right)
        R4 : float - Radius of curvature of the fourth surface (positive if center to the right)
        d1 : float - Thickness of the first lens
        d2 : float - Thickness of the second lens
        d3 : float - Thickness of the third lens
        n1 : float - Refractive index of the first lens material
        n2 : float - Refractive index of the second lens material
        n3 : float - Refractive index of the third lens material
        '''
        self.R1 = R1
        self.R2 = R2
        self.R3 = R3
        self.R4 = R4
        self.d1 = d1
        self.d2 = d2
        self.d3 = d3
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3
    def matrix(self):       # Calculate the transfer matrix for the triplet using the provided parameters
        return triplet_matrix(self.R1, self.R2, self.R3, self.R4, self.d1, self.d2, self.d3, self.n1, self.n2, self.n3)
    def focal_length(self): # Calculate the focal length of the triplet using the transfer matrix
        return 1 / (-self.matrix()[1,0])
    
class FreeSpace:
    def __init__(self, d, n=1):
        '''
        d : float - Distance of free space
        '''
        self.d = d
        self.n = n
    def matrix(self):       # Calculate the transfer matrix for free space using the provided distance and refractive index
        return translation_matrix(self.d, self.n)

class Eye:
    def __init__(self, f_eye=17, n_eye=1.336):
        '''
        f_eye : float - Focal length of the eye's lens system (default is 17 mm)
        n_eye : float - Refractive index of the eye's lens system (default is 1.336 for the human eye)
        '''
        self.f_eye = f_eye
        self.n_eye = n_eye
    def matrix(self):       # Calculate the transfer matrix for the eye using the provided focal length and refractive index
        return thin_lens_transfer_matrix(self.f_eye)
    
class Object:
    def __init__(self, image_array, distance, height):
        '''
        image_array : 2D numpy array - The image array representing the object
        distance : float - Distance of the object from the optical system
        height : float - Height of the object
        '''
        self.image_array = image_array
        self.distance = distance
        self.height = height

class ObjectInfinity:
    def __init__(self, image_array, angular_size, unit='deg'):
        '''
        Image of the sky as seen from the telescope, where every pixel is one direction.
        image_array is the image, grayscale or RGB.
        angular_size is the angular height of the whole image in the given unit.
        unit is rad, deg, arcmin or arcsec.
        The angular size is stored in radians and pixel_angle is the angle of one pixel.
        '''
        self.image_array = image_array
        self.unit = unit
        self._to_rad = {'rad': 1.0, 'deg': np.pi / 180, 'arcmin': np.pi / 10800, 'arcsec': np.pi / 648000}[unit]
        self.angular_size = angular_size * self._to_rad
        self.pixel_angle = self.angular_size / image_array.shape[0]
    def to_radians(self, value):    # Convert an angle given in the unit of the object to radians
        return value * self._to_rad

class Sensor:
    def __init__(self, sensor_preset=None, pixel_size=None, resolution=None):
        '''
        sensor_preset : str - Standard sensor preset option
        pixel_size : float - Size of each pixel in the sensor (in mm)
        resolution : tuple - Resolution of the sensor as (width, height) in pixels
        '''

        if sensor_preset is not None:
            preset = sensor_preset
            if preset == 'Microscopy_SCMOS': # Andor Zyla 4.2
                self.pixel_size = 0.0065
                self.resolution = (2048, 2048)
            elif preset == 'Microscopy_EMCCD': # Andor iXon Ultra 897
                self.pixel_size = 0.013
                self.resolution = (512, 512)
            elif preset == 'Microscopy_CCD': # Andor iKon-M 934
                self.pixel_size = 0.013
                self.resolution = (1024, 1024)
            elif preset == 'Astro_CCD': # Kodak KAF-8300
                self.pixel_size = 0.0054
                self.resolution = (3326, 2504)
            elif preset == 'Astro_CMOS': # Sony IMX455
                self.pixel_size = 0.00376
                self.resolution = (9568, 6380)
            elif preset.startswith('Ideal_square_') and preset.endswith('um'):
                match = re.fullmatch(r'Ideal_square_(\d+(?:\.\d+)?)um', preset)
                if match:
                    self.pixel_size = float(match.group(1)) * 0.001
                    self.resolution = (1000, 1000)
            elif preset.startswith('Ideal_hd_') and preset.endswith('um'):
                match = re.fullmatch(r'Ideal_hd_(\d+(?:\.\d+)?)um', preset)
                if match:
                    self.pixel_size = float(match.group(1)) * 0.001
                    self.resolution = (1920, 1080)
        else:
            self.pixel_size = pixel_size
            self.resolution = resolution