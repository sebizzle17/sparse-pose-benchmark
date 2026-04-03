import os
from glob import glob
from setuptools import setup

package_name = 'data_parser'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

        # include launch files
        (os.path.join('share', package_name), glob('launch/*launch.[pxy][yma]')),

        # include config files
        (os.path.join('share', package_name), glob('config/*'))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rayan',
    maintainer_email='rayan.armani@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'serial_reader = data_parser.serial_reader:main',
            'synchronizer = data_parser.synchronizer:main',
            'user_input = data_parser.user_input:main',
            'monitor  = data_parser.monitor:main'
            ],
    },
)
