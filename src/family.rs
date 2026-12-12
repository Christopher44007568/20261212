use crate::types::Action;

pub const NETLINK_ROUTE: u16 = 0;
pub const NETLINK_GENERIC: u16 = 16;

/// Static description of a Netlink protocol family: which connection
/// versions are accepted, how message types map to actions, and which
/// attribute types are nested containers even without NLA_F_NESTED.
#[derive(Debug)]
pub struct FamilySpec {
    pub family: u16,
    pub name: &'static str,
    pub versions: &'static [u16],
    pub actions: &'static [(u16, &'static str)],
    pub nested_types: &'static [u16],
}

static ROUTE: FamilySpec = FamilySpec {
    family: NETLINK_ROUTE,
    name: "rtnetlink",
    versions: &[0],
    actions: &[
        (16, "RTM_NEWLINK"),
        (17, "RTM_DELLINK"),
        (18, "RTM_GETLINK"),
        (20, "RTM_NEWADDR"),
        (21, "RTM_DELADDR"),
        (24, "RTM_NEWROUTE"),
        (25, "RTM_DELROUTE"),
        (26, "RTM_GETROUTE"),
    ],
    nested_types: &[18, 26], // IFLA_LINKINFO, IFLA_AF_SPEC
};

static NLCTRL: FamilySpec = FamilySpec {
    family: NETLINK_GENERIC,
    name: "nlctrl",
    versions: &[1, 2],
    actions: &[
        (1, "CTRL_CMD_NEWFAMILY"),
        (2, "CTRL_CMD_DELFAMILY"),
        (3, "CTRL_CMD_GETFAMILY"),
        (7, "CTRL_CMD_NEWMCAST_GRP"),
        (9, "CTRL_CMD_GETMCAST_GRP"),
    ],
    nested_types: &[6, 7], // CTRL_ATTR_OPS, CTRL_ATTR_MCAST_GROUPS
};

static FAMILIES: &[&FamilySpec] = &[&ROUTE, &NLCTRL];

pub fn lookup(family: u16) -> Option<&'static FamilySpec> {
    FAMILIES.iter().copied().find(|s| s.family == family)
}

pub fn resolve_action(spec: Option<&FamilySpec>, ty: u16) -> Action {
    if let Some(spec) = spec {
        if let Some((_, name)) = spec.actions.iter().find(|(t, _)| *t == ty) {
            return Action::Known { ty, name };
        }
    }
    Action::Unknown { ty }
}

pub fn is_nested(spec: Option<&FamilySpec>, ty: u16) -> bool {
    spec.is_some_and(|s| s.nested_types.contains(&ty))
}
