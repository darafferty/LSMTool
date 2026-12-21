import re

# Define the valid columns here as dictionaries. The entry key is the lower-case
# name of the column, the entry value is the key used in the astropy table of
# the SkyModel object. For details, see:
# https://www.astron.nl/lofarwiki/doku.php?id=public:user_software:documentation:makesourcedb

ALLOWED_COLUMN_NAMES = {
    "name": "Name",
    "type": "Type",
    "patch": "Patch",
    "ra": "Ra",
    "dec": "Dec",
    "i": "I",
    "q": "Q",
    "u": "U",
    "v": "V",
    "majoraxis": "MajorAxis",
    "minoraxis": "MinorAxis",
    "orientation": "Orientation",
    "orientationisabsolute": "OrientationIsAbsolute",
    "ishapelet": "IShapelet",
    "qshapelet": "QShapelet",
    "ushapelet": "UShapelet",
    "vshapelet": "VShapelet",
    "category": "Category",
    "logarithmicsi": "LogarithmicSI",
    "rotationmeasure": "RotationMeasure",
    "polarizationangle": "PolarizationAngle",
    "polarizedfraction": "PolarizedFraction",
    "referencewavelength": "ReferenceWavelength",
    "referencefrequency": "ReferenceFrequency",
    "spectralindex": "SpectralIndex",
}

ALLOWED_COLUMN_UNITS = {
    "name": None,
    "type": None,
    "patch": None,
    "ra": "degree",
    "dec": "degree",
    "i": "Jy",
    "i-apparent": "Jy",
    "q": "Jy",
    "u": "Jy",
    "v": "Jy",
    "majoraxis": "arcsec",
    "minoraxis": "arcsec",
    "orientation": "degree",
    "orientationisabsolute": None,
    "ishapelet": None,
    "qshapelet": None,
    "ushapelet": None,
    "vshapelet": None,
    "category": None,
    "logarithmicsi": None,
    "rotationmeasure": "rad/m^2",
    "polarizationangle": "rad",
    "polarizedfraction": "PolarizedFraction",
    "referencewavelength": "ReferenceWavelength",
    "referencefrequency": "Hz",
    "spectralindex": None,
}

ALLOWED_COLUMN_DEFAULTS = {
    "name": "N/A",
    "type": "N/A",
    "patch": "N/A",
    "ra": 0.0,
    "dec": 0.0,
    "i": 0.0,
    "q": 0.0,
    "u": 0.0,
    "v": 0.0,
    "majoraxis": 0.0,
    "minoraxis": 0.0,
    "orientation": 0.0,
    "orientationisabsolute": "false",
    "ishapelet": "N/A",
    "qshapelet": "N/A",
    "ushapelet": "N/A",
    "vshapelet": "N/A",
    "category": 2,
    "logarithmicsi": "true",
    "rotationmeasure": 0.0,
    "polarizationangle": 0.0,
    "polarizedfraction": 0.0,
    "referencewavelength": "N/A",
    "referencefrequency": 0.0,
    "spectralindex": [0.0],
}

REQUIRED_COLUMN_NAMES = ["Name", "Type", "Ra", "Dec", "I"]

ALLOWED_VO_SERVICES = {
    "nvss": "http://vizier.u-strasbg.fr/viz-bin/votable/-A?-source=VIII/65&amp;",
    "wenss": "http://vizier.u-strasbg.fr/viz-bin/votable/-A?-source=VIII/62A&amp;",
    "vlssr": "http://vizier.u-strasbg.fr/viz-bin/votable/-A?-source=VIII/97&amp;",
}

FORMAT_LINE_REGEX = re.compile(
    r"""(?xsmi)
    \#?\s*                      # optional comment opens format string
    (?P<fmt>format\s*=\s*)?     # optional opening "format" specifier
    (?P<bracket>\()?            # optional opening bracket "("
        (?P<columns>[^\n\)]+?)  # column definitions (match anything except
                                # newline non-greedily)
    (?(bracket)\)|)             # optional closing bracket matched only if
                                # opening bracket present
    (?P<fmt_tail>               # optional format specifier following column
      (?(fmt)|(\s*=\s*)format)  # definitions. Only matched if opening "format"
    )                           # is missing.
    \s*$                        # trailing whitespace up to line end
    """
)
