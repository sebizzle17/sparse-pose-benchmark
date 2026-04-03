FROM ros:foxy-ros-base-focal
ARG USERNAME=USERNAME
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# Create the user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    #
    # [Optional] Add sudo support. Omit if you don't need to install software after connecting.
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME
RUN apt-get update && apt-get upgrade -y
RUN apt-get install -y python3-pip python3-colcon-common-extensions 
#udev usbutils tcpdump iputils-ping curl


# Install ROS 2 dependencies
RUN apt-get install -y ros-foxy-ament-cmake ros-foxy-sensor-msgs xterm python3-tk

# Install additional Python packages
RUN pip3 install pyserial pandas numpy scikit-learn scipy pyyaml polars rosbags tqdm matplotlib vqf seaborn

ENV SHELL /bin/bash
USER $USERNAME
CMD ["/bin/bash"]

# RUN echo 'source /opt/ros/foxy/setup.bash' >> /root/.bashrc
RUN echo 'source /opt/ros/foxy/setup.bash' >> /home/$USERNAME/.bashrc
RUN echo 'source /home/ws/install/setup.bash' >> /home/$USERNAME/.bashrc

# Fix permissions for rosdep
RUN rosdep fix-permissions