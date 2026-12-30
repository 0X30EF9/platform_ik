ARG BASE_IMAGE=ros:jazzy-ros-base
FROM ${BASE_IMAGE}

ARG USER_ID=1000
ARG GROUP_ID=1000
ARG USERNAME=rosuser
ARG INSTALL_CASADI=0
ARG INSTALL_SIM=0

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=jazzy \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    python3-pip \
    python3-venv \
    ros-jazzy-rmw-cyclonedds-cpp \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# Idempotently create non-root user matching host UID/GID (Ubuntu 24.04 safe).
RUN set -eux; \
    existing_user="$(getent passwd "${USER_ID}" | cut -d: -f1 || true)"; \
    if [ -n "${existing_user}" ] && [ "${existing_user}" != "${USERNAME}" ]; then \
      userdel -r "${existing_user}" 2>/dev/null || userdel "${existing_user}"; \
    fi; \
    existing_group="$(getent group "${GROUP_ID}" | cut -d: -f1 || true)"; \
    if [ -n "${existing_group}" ] && [ "${existing_group}" != "${USERNAME}" ]; then \
      groupdel "${existing_group}" 2>/dev/null || true; \
    fi; \
    if ! getent group "${USERNAME}" >/dev/null 2>&1; then \
      groupadd --gid "${GROUP_ID}" "${USERNAME}"; \
    fi; \
    if ! id -u "${USERNAME}" >/dev/null 2>&1; then \
      useradd --uid "${USER_ID}" --gid "${GROUP_ID}" -m -s /bin/bash "${USERNAME}"; \
    fi; \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USERNAME}"; \
    chmod 0440 "/etc/sudoers.d/${USERNAME}"

# Create venv inheriting ROS 2 system site-packages (rclpy) and pre-install IK dependencies.
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir \
       "numpy>=1.24" "scipy>=1.10" "pin>=3.0" "roslibpy>=1.6" "opencv-python-headless>=4.8" \
    && /opt/venv/bin/pip install --no-cache-dir --ignore-installed "pytest>=7.4" \
    && if [ "${INSTALL_CASADI}" = "1" ]; then /opt/venv/bin/pip install --no-cache-dir "casadi>=3.6"; fi \
    && if [ "${INSTALL_SIM}" = "1" ]; then /opt/venv/bin/pip install --no-cache-dir "mujoco>=3.3" "pillow>=10"; fi \
    && mkdir -p /workspaces/platform_ik \
    && chown -R "${USER_ID}:${GROUP_ID}" /opt/venv /workspaces

WORKDIR /workspaces/platform_ik

COPY docker/entrypoint.sh /ros_entrypoint_custom.sh
RUN sed -i 's/\r$//' /ros_entrypoint_custom.sh && chmod +x /ros_entrypoint_custom.sh

USER ${USERNAME}
ENTRYPOINT ["/ros_entrypoint_custom.sh"]
CMD ["/bin/bash"]
